"""The MDP of sim/env.py on the GPU (torch), shared by the GPU simulation backends (MuJoCo Warp, Metamorphysics).

A backend simulates one control step for all environments and exposes the MuJoCo state layout of the task models
(qpos: arm n (the Panda 7, the Piper 6), fingers 2, part 7 (pos, quat wxyz); qvel: arm n, fingers 2, part 6 (world linear velocity of the part
frame, angular velocity in the part frame)), so that reset-bank states load unchanged. Everything else - actions to
PD targets, the gripper latch, proprioception history, rewards and terminations - is the CPU environment's, in torch.

The task of each environment is fixed when the backend is built (its world belongs to that task's model);
set_states may load any bank state of the same task.
"""
from __future__ import annotations

import numpy as np
import torch

from ..env import HISTORY, OPEN_LATCH, PROPRIO_DIM, EnvConfig
from ..bayonet import Bayonet
from ..kinematics import ArmDynamics, FrankaFK
from ..nut_turns import NutTurns
from ..robot import ARM_DOF, FINGER_OPEN, Indices, quat_to_mat
from ..robot_spec import ROBOT
from ..scene import ARM_KD, ARM_KP, TORQUE_LIMIT, VELOCITY_LIMIT
from ..tasks import TASKS, goal_pose, scene_pose

NQ, NV = ROBOT.n_q, ROBOT.n_v                         # Panda: 16, 15
_n = ARM_DOF
ARM_Q, FINGER_Q, PART_Q = slice(0, _n), slice(_n, _n + 2), slice(_n + 2, _n + 9)
ARM_V, FINGER_V, PART_V = slice(0, _n), slice(_n, _n + 2), slice(_n + 2, _n + 8)
PART_P, PART_QUAT = slice(_n + 2, _n + 5), slice(_n + 5, _n + 9)


class TorchFK:
    """sim/kinematics.FrankaFK in torch: TCP pose and twist from the arm joints."""

    def __init__(self, fk, device):
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.pos, self.rot = f(fk.pos), f(fk.rot)
        self.base_pos, self.base_rot, self.tcp_pos = f(fk.base_pos), f(fk.base_rot), f(fk.tcp_pos)

    def forward(self, q):
        N = q.shape[0]
        R = self.base_rot.expand(N, 3, 3)
        p = self.base_pos.expand(N, 3)
        origins, axes = [], []
        c, s = torch.cos(q), torch.sin(q)
        for i in range(ARM_DOF + 1):
            p = p + R @ self.pos[i]
            R = R @ self.rot[i]
            if i < ARM_DOF:
                origins.append(p); axes.append(R[:, :, 2])
                x, y = R[:, :, 0], R[:, :, 1]
                ci, si = c[:, i, None], s[:, i, None]
                R = torch.stack([ci * x + si * y, ci * y - si * x, R[:, :, 2]], 2)     # R @ Rz(q_i)
        tcp = p + R @ self.tcp_pos
        return dict(origins=torch.stack(origins, 1), axes=torch.stack(axes, 1), tcp_p=tcp, tcp_R=R)

    @staticmethod
    def tcp_twist(fk, qd):
        w = (fk["axes"] * qd[:, :, None]).sum(1)
        lin = (qd[:, :, None] * torch.cross(fk["axes"], fk["tcp_p"][:, None, :] - fk["origins"], dim=2)).sum(1)
        return lin, w


def mat_to_quat(R):
    """sim/env._mat_to_quat_batch in torch (Shepperd, w >= 0)."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    c = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], 1)
    k = torch.argmax(c, 1)
    s = torch.sqrt(torch.clamp(c.gather(1, k[:, None])[:, 0], min=1e-30)) * 2
    a21, a12, a02, a20, a10, a01 = R[:, 2, 1], R[:, 1, 2], R[:, 0, 2], R[:, 2, 0], R[:, 1, 0], R[:, 0, 1]
    cand = torch.stack([torch.stack([s / 4, (a21 - a12) / s, (a02 - a20) / s, (a10 - a01) / s], 1),
                        torch.stack([(a21 - a12) / s, s / 4, (a01 + a10) / s, (a02 + a20) / s], 1),
                        torch.stack([(a02 - a20) / s, (a01 + a10) / s, s / 4, (a12 + a21) / s], 1),
                        torch.stack([(a10 - a01) / s, (a02 + a20) / s, (a12 + a21) / s, s / 4], 1)], 1)
    q = cand[torch.arange(len(R), device=R.device), k]
    return q * torch.where(q[:, :1] < 0, -1.0, 1.0)


def quat_to_mat_t(q):
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


class GpuAssemblyEnv:
    """BatchedAssemblyEnv's interface (set_states, observe, step, horizon, t, task, N) over a GPU backend.

    backend: built for (task_names, task_of_env), with
      substeps (per environment), qpos (N, 16) and qvel (N, 15) torch views of the current state,
      write(env_ids, qpos, qvel) and simulate(ctrl (N, n + 1)) -> (velocity violation (N,) bool, mean torque (N, n)).
    model: a compiled MuJoCo task model (all share the robot), for the kinematics and the joint ranges.
    """

    def __init__(self, backend, task_names, task_of_env, ecfg: EnvConfig, model, device):
        self.backend, self.ecfg, self.dev = backend, ecfg, torch.device(device)
        self.task_names = list(task_names)
        self.task = np.asarray(task_of_env, dtype=np.int64).copy()
        self.N = len(self.task)
        self.horizon = int(round(ecfg.horizon_s / ecfg.control_dt))
        self.t = np.zeros(self.N, dtype=np.int64)
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.dev)
        self.task_t = torch.as_tensor(self.task, device=self.dev)
        self.fk = TorchFK(FrankaFK(model), self.dev)
        self.dyn = ArmDynamics(model, FrankaFK(model), self.dev)
        jnt_range = Indices(model).jnt_range
        self.vlim = f(VELOCITY_LIMIT) * ecfg.velocity_limit_scale
        self.tlim = f(TORQUE_LIMIT)
        self.jlo, self.jhi = f(jnt_range[:, 0]), f(jnt_range[:, 1])
        self.kp_t = f(ARM_KP)
        self.last_force = torch.zeros(self.N, device=self.dev)        # the last step's TCP force estimate
        self.scale = f(ecfg.action_scale_joints) if len(ecfg.action_scale_joints) else ecfg.action_scale
        kp, gk = [], []
        for name in self.task_names:
            t = TASKS[name]
            kp.append(np.asarray(t.keypoints))
            ppos, pquat = goal_pose(t)
            gk.append(ppos + np.asarray(t.keypoints) @ quat_to_mat(pquat).T)
        self.keypoints, self.goal_kp = f(np.stack(kp)), f(np.stack(gk))
        # each environment's goal keypoints (a pick-up task's: its tray slot's, raised; set_states) and success tolerance
        from ..movable_tray import LIFT_HOLD_S, LIFT_TOLERANCE
        self.pick = np.array([bool(TASKS[n].pick) for n in self.task_names])
        # a pick-up task succeeds after its part has stayed within tolerance of the goal this many steps in a row
        self.pick_t = torch.as_tensor(self.pick, device=self.dev)[self.task_t]
        self.hold_steps = int(np.ceil(LIFT_HOLD_S / ecfg.control_dt - 1e-9))
        self.hold = torch.zeros(self.N, dtype=torch.int64, device=self.dev)
        self.lift_phi = torch.zeros(self.N, device=self.dev)       # the lift reward's potential at the last step
        self.goal = self.goal_kp[self.task_t].clone()
        self.success_tol = torch.where(torch.as_tensor(self.pick, device=self.dev)[self.task_t],
                                       torch.tensor(LIFT_TOLERANCE, device=self.dev),
                                       torch.tensor(ecfg.success_threshold, device=self.dev))
        self.prev_action = torch.zeros(self.N, ARM_DOF + 1, device=self.dev)
        from ..env import _parked_tray
        self.tray = f(np.tile(_parked_tray(), (self.N, 1)))         # the movable tray's poses [x, y, yaw, base_z]
        self.grip_cmd = torch.zeros(self.N, device=self.dev)
        self.hist = torch.zeros(self.N, HISTORY, PROPRIO_DIM, device=self.dev)
        self.turns = NutTurns(self.task_names, self.task, ecfg.nut_turns, self.dev)
        self.bayonet = Bayonet(self.task_names, self.task, self.dev)
        nut = np.array([TASKS[n].family == "nut" for n in self.task_names])[self.task]
        self.horizon_env = np.where(nut, int(round(ecfg.nut_horizon_s / ecfg.control_dt)), self.horizon)

    def close(self):
        self.backend.close()

    # ------------------------------------------------------------- state helpers
    def set_states(self, env_ids, states, task_ids=None, tray=None):
        """tray: (k, 4) the movable tray's poses [x, y, yaw, base_z] (movable_tray.TrayPose; None: parked)."""
        env_ids = np.asarray(env_ids)
        if task_ids is not None and (np.asarray(task_ids) != self.task[env_ids]).any():
            raise ValueError("GPU backends keep the task of each environment fixed")
        if len(env_ids) == 0:
            return
        states = np.asarray(states)
        if states.shape[1] == 1 + NQ + NV + 4:              # (banks with the tray's pose appended: [state, tray])
            tray = states[:, -4:] if tray is None else tray
            states = states[:, :-4]
        s = torch.as_tensor(states, dtype=torch.float32, device=self.dev)
        ids = torch.as_tensor(env_ids, device=self.dev)
        if self.ecfg.movable_tray:
            from ..env import _parked_tray
            tr = np.tile(_parked_tray(), (len(env_ids), 1)) if tray is None else np.asarray(tray, float).reshape(-1, 4)
            self.tray[ids] = torch.as_tensor(tr, dtype=torch.float32, device=self.dev)
            self.backend.set_tray(ids, self.tray[ids])
        self.backend.write(ids, s[:, 1:1 + NQ], s[:, 1 + NQ:1 + NQ + NV])
        self.goal[ids] = self.goal_kp[self.task_t[ids]]
        for k in np.unique(self.task[env_ids]):
            if self.pick[k]:
                from ..movable_tray import lift_goal_keypoints
                sel = env_ids[self.task[env_ids] == k]
                self.goal[sel] = torch.as_tensor(lift_goal_keypoints(TASKS[self.task_names[k]].pick,
                                                                     self.tray[sel].cpu().numpy()),
                                                 dtype=torch.float32, device=self.dev)
        self.t[env_ids] = 0
        self.hold[ids] = 0
        self.lift_phi[ids] = self._lift_phi()[ids]
        self.prev_action[ids] = 0.0
        self.last_force[ids] = 0.0
        finger = s[:, 1 + ARM_DOF:1 + ARM_DOF + 2].mean(1)
        self.grip_cmd[ids] = torch.where(finger > OPEN_LATCH, FINGER_OPEN, self.ecfg.grip_close)
        self.hist[ids] = self._proprio(ids)[:, None, :]
        qpos = s[:, 1:1 + NQ]
        self.turns.reset(ids, qpos[:, PART_P], qpos[:, PART_QUAT])
        self.bayonet.reset(ids, qpos[:, PART_P], qpos[:, PART_QUAT])

    def _proprio(self, ids=None):
        qpos, qvel = self.backend.qpos, self.backend.qvel
        if ids is not None:
            qpos, qvel = qpos[ids], qvel[ids]
        fk = self.fk.forward(qpos[:, ARM_Q])
        lin, ang = self.fk.tcp_twist(fk, qvel[:, ARM_V])
        quat = mat_to_quat(fk["tcp_R"])
        quat = quat * torch.where(quat[:, 1:2] < 0, -1.0, 1.0)
        prev = self.prev_action if ids is None else self.prev_action[ids]
        return torch.cat([fk["tcp_p"], quat, lin, ang, qpos[:, ARM_Q], qpos[:, FINGER_Q], prev], 1)

    def observe_torch(self):
        qpos = self.backend.qpos
        fk = self.fk.forward(qpos[:, ARM_Q])
        return dict(proprio=self.hist.reshape(self.N, -1).clone(), task=self.task_t.clone(),
                    tcp_p=fk["tcp_p"], tcp_R=fk["tcp_R"], part_p=qpos[:, PART_P].clone(), part_q=qpos[:, PART_QUAT].clone(),
                    finger=qpos[:, FINGER_Q].clone(), **(dict(tray=self.tray.clone()) if self.ecfg.movable_tray else {}))

    def observe(self):
        return {k: v.cpu().numpy() for k, v in self.observe_torch().items()}

    # ------------------------------------------------------------- dynamics
    def _clamp_lead(self, q, lead):
        """The joint targets' lead scaled down (all joints alike) so that its stiffness torque kp * lead maps to a TCP
        force (the least-squares f of J_v^T f = tau, as ArmDynamics.tcp_force) of at most ecfg.force_clamp."""
        _, O, A, tcp = self.dyn.inertia_matrix(q)
        Jt = torch.cross(A, tcp[:, None] - O, dim=2)                           # (N, n, 3): J_v^T
        tau = self.kp_t * lead
        f = torch.linalg.solve(Jt.transpose(1, 2) @ Jt + 1e-6 * torch.eye(3, device=q.device),
                               Jt.transpose(1, 2) @ tau[:, :, None])[:, :, 0].norm(dim=1)
        return lead * (self.ecfg.force_clamp / f.clamp_min(1e-9)).clamp(max=1.0)[:, None]

    def step(self, action, during=None):
        """during: called once the step's work is all queued on the device, before its results are read back (host work
        that then runs alongside the physics)."""
        a = torch.as_tensor(np.asarray(action) if not torch.is_tensor(action) else action, dtype=torch.float32,
                            device=self.dev)
        q = self.backend.qpos[:, ARM_Q]
        ctrl = torch.empty(self.N, ARM_DOF + 1, device=self.dev)
        ctrl[:, :ARM_DOF] = torch.minimum(torch.maximum(q + self.scale * a[:, :ARM_DOF], self.jlo), self.jhi)
        if self.ecfg.force_clamp > 0:
            lead = ctrl[:, :ARM_DOF] - q
            clamped = self._clamp_lead(q, lead)
            if self.ecfg.clamp_near_z > 0:
                e = self.ecfg
                near = (self.fk.forward(q)["tcp_p"][:, 2] < e.clamp_near_z) | (self.last_force > e.clamp_near_force) \
                    | (torch.nan_to_num(self.assembly_distance(), nan=1e3) < e.clamp_near_goal)
                clamped = torch.where(near[:, None], clamped, lead)
            ctrl[:, :ARM_DOF] = q + clamped
        g = self.ecfg.grip_deadband
        self.grip_cmd = torch.where(a[:, ARM_DOF] > g, FINGER_OPEN,
                                    torch.where(a[:, ARM_DOF] < -g, self.ecfg.grip_close, self.grip_cmd))
        ctrl[:, ARM_DOF] = self.grip_cmd
        q0, qd0 = q.clone(), self.backend.qvel[:, ARM_V].clone()
        slip0 = self._part_in_tcp() if self.ecfg.slip_cost > 0 else None
        viol, tau = self.backend.simulate(ctrl)
        self.last_tau, self.last_lead = tau, ctrl[:, :ARM_DOF] - q0      # (the arm's joint torques, its targets' lead)
        self.t += 1
        qpos, qvel = self.backend.qpos, self.backend.qvel
        nonfinite = ~(torch.isfinite(qpos).all(1) & torch.isfinite(qvel).all(1)) | (qpos.abs() > 1e6).any(1)
        qd = torch.nan_to_num(qvel[:, ARM_V])
        cost = self.ecfg.cost_coef * ((a ** 2).sum(1) + ((qd / self.vlim) ** 2).sum(1)
                                      + ((torch.nan_to_num(tau) / self.tlim) ** 2).sum(1))
        d_asm = torch.nan_to_num(self.assembly_distance(), nan=1e3)
        if self.ecfg.force_limit > 0:
            z = torch.nan_to_num
            force = self.dyn.tcp_force(z(q0), z(qd0), z(qpos[:, ARM_Q]), z(qvel[:, ARM_V]), z(tau), self.ecfg.control_dt)
            viol = viol | (force > self.ecfg.force_limit)
            self.last_force = force
            cost = cost + self.ecfg.force_cost * (force / self.ecfg.force_limit) ** 2
        if slip0 is not None:
            cost = cost + self.ecfg.slip_cost * self._slip(slip0)
        if self.ecfg.tcp_speed_cost > 0:          # (EnvConfig.tcp_speed_cost: the TCP above tcp_speed_limit)
            lin = self.fk.tcp_twist(self.fk.forward(torch.nan_to_num(qpos[:, ARM_Q])), qd)[0]
            over = torch.relu(lin.norm(dim=1) / self.ecfg.tcp_speed_limit - 1.0)
            self.last_tcp_speed = lin.norm(dim=1)
            cost = cost + self.ecfg.tcp_speed_cost * over ** 2
        part_p, part_q = torch.nan_to_num(qpos[:, PART_P]), torch.nan_to_num(qpos[:, PART_QUAT])
        self.bayonet.update(part_p, part_q)
        safety = viol | nonfinite | self.bayonet.pushed()       # (a BNC plug pushed through its socket's studs)
        self.turns.update(part_p, part_q)
        threaded = self.turns.advance()
        near = d_asm < self.success_tol
        # a pick-up task: every keypoint at least its goal's height less the tolerance (no lateral or upper bound), for
        # LIFT_HOLD_S in a row
        shortfall = torch.nan_to_num(self.lift_shortfall(), nan=1e3)
        lifted = shortfall < self.success_tol
        self.hold = torch.where(lifted, self.hold + 1, torch.zeros_like(self.hold))
        near = torch.where(self.pick_t, self.hold >= self.hold_steps, near)
        seated = near & self.turns.ok() & self.bayonet.ok()
        # a pick-up task: a part lifted above LIFT_MAX_HEIGHT is a safety failure; the lift reward (EnvConfig.lift_reward)
        from ..movable_tray import LIFT_HEIGHT, LIFT_MAX_HEIGHT
        safety = safety | (self.pick_t & (LIFT_HEIGHT - shortfall > LIFT_MAX_HEIGHT))
        phi = self._lift_phi()
        lift = torch.where(self.pick_t, phi - self.lift_phi, torch.zeros_like(phi))
        self.lift_phi = phi
        success = (seated | self.turns.started(self.ecfg.nut_success_turns)) & ~safety
        reward = success.float() - cost + self.ecfg.nut_turn_reward * threaded - self.ecfg.safety_penalty * safety.float() \
            + self.ecfg.lift_reward * lift
        self.prev_action = a.clone()
        prop = torch.nan_to_num(self._proprio())
        self.hist = torch.cat([self.hist[:, 1:], prop[:, None]], 1)
        if during is not None:
            during()
        out = {k: v.cpu().numpy() for k, v in dict(reward=reward, success=success, safety=safety, d_asm=d_asm,
                                                    cost=cost, unstable=nonfinite).items()}
        timeout = (self.t >= self.horizon_env) & ~out["success"] & ~out["safety"]
        info = dict(success=out["success"], safety=out["safety"], timeout=timeout, d_asm=out["d_asm"].astype(np.float64),
                    cost=out["cost"].astype(np.float64), unstable=out["unstable"])
        return out["reward"].astype(np.float32), out["success"] | out["safety"] | timeout, info

    def _part_in_tcp(self):
        """The part's position and rotation in the TCP's frame, and whether the fingers are closed on it."""
        qpos = torch.nan_to_num(self.backend.qpos)
        fk = self.fk.forward(qpos[:, ARM_Q])
        Rt = fk["tcp_R"].transpose(1, 2)
        p = (Rt @ (qpos[:, PART_P] - fk["tcp_p"])[:, :, None])[:, :, 0]
        R = Rt @ quat_to_mat_t(qpos[:, PART_QUAT] / qpos[:, PART_QUAT].norm(dim=1, keepdim=True).clamp_min(1e-9))
        f = qpos[:, FINGER_Q].mean(1)
        return p, R, (f < FINGER_OPEN - 0.003) & (p.norm(dim=1) < 0.04)

    def _slip(self, before):
        """Per environment: the held part's shift [mm] plus turn [deg] in the gripper over the step (at most 20)."""
        p0, R0, held0 = before
        p1, R1, held1 = self._part_in_tcp()
        turn = torch.rad2deg(torch.arccos((((R0.transpose(1, 2) @ R1).diagonal(dim1=1, dim2=2).sum(1) - 1) / 2).clamp(-1, 1)))
        slip = ((p1 - p0).norm(dim=1) * 1000 + turn).clamp(max=20.0)
        return torch.where(held0 & held1, slip, torch.zeros_like(slip))

    def _lift_phi(self):
        """The lift reward's potential: the part's height above its slot (its lowest keypoint's, relative to the slot's),
        clipped to [0, LIFT_REWARD_HEIGHT], as a fraction of LIFT_REWARD_HEIGHT (0 for NaN)."""
        from ..movable_tray import LIFT_HEIGHT, LIFT_REWARD_HEIGHT
        h = torch.nan_to_num(LIFT_HEIGHT - self.lift_shortfall(), nan=0.0)
        return h.clamp(0.0, LIFT_REWARD_HEIGHT) / LIFT_REWARD_HEIGHT

    def lift_shortfall(self):
        """How far the part's lowest keypoint (relative to its goal's) is below its goal keypoint's height (a pick-up
        task's success measure; negative: above)."""
        qpos = self.backend.qpos
        R = quat_to_mat_t(qpos[:, PART_QUAT] / qpos[:, PART_QUAT].norm(dim=1, keepdim=True))
        kp = qpos[:, None, PART_P] + torch.einsum("nij,nkj->nki", R, self.keypoints[self.task_t])
        return (self.goal[:, :, 2] - kp[:, :, 2]).amax(1)

    def assembly_distance(self):
        qpos = self.backend.qpos
        R = quat_to_mat_t(qpos[:, PART_QUAT] / qpos[:, PART_QUAT].norm(dim=1, keepdim=True))
        kp = qpos[:, None, PART_P] + torch.einsum("nij,nkj->nki", R, self.keypoints[self.task_t])
        return (kp - self.goal).norm(dim=2).amax(1)
