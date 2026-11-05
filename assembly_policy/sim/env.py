"""Batched multi-task assembly simulator on CPU MuJoCo (mujoco.rollout thread pool).

One control step = hold a joint-position target for `substeps` physics steps entirely in
C (rollout), grouped by task model. Observations are compact (poses, joints, history);
point clouds are synthesized on the learner (see obs.py).

MDP (after Sec. IV-C/IV-D of the AlphaNIST paper):
  action a in R^(n+1): n relative joint-position increments (q_target = q + scale*a; the Panda n = 7, the Piper 6)
  and a binary gripper command (a[n] < 0 closes); reward 1[d_asm < 1 mm] once, minus a control
  cost; termination on success, arm joint velocity limit, or 15 s horizon (time-out).
"""
from __future__ import annotations

from dataclasses import dataclass

import threading
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import torch
from mujoco import rollout

from .bayonet import Bayonet
from .kinematics import ArmDynamics, FrankaFK
from .nut_turns import NutTurns
from .robot import ARM_DOF, FINGER_OPEN, Indices, quat_to_mat
from .robot_spec import ROBOT
from .scene import ARM_KD, ARM_KP, TORQUE_LIMIT, VELOCITY_LIMIT, PhysicsConfig, build_xml
from .tasks import TASKS, goal_pose, scene_pose

STATE_SPEC = mujoco.mjtState.mjSTATE_FULLPHYSICS
PROPRIO_DIM = ROBOT.proprio_dim   # tcp pose 7, twist 6, arm joints n, fingers 2, previous action n + 1 (Panda: 30)
PREV_ARM = slice(13 + ARM_DOF + 2, 13 + 2 * ARM_DOF + 2)   # the previous arm action's columns of a proprio frame
OPEN_LATCH = 0.9 * FINGER_OPEN      # fingers at least this open start a reset with the gripper command open
HISTORY = 5


def parse_scales(s):
    """'0.02+...' (a scale per arm joint; '+', ',' or ':' separated, '+' survives sbatch --export) -> tuple;
    '' -> () (use the scalar action_scale)."""
    if not s:
        return ()
    if not isinstance(s, str):
        return tuple(float(x) for x in s)
    v = tuple(float(x) for x in s.replace("+", ",").replace(":", ",").split(","))
    assert len(v) == ARM_DOF, f"--action-scale-joints needs {ARM_DOF} values, got {s!r}"
    return v


@dataclass
class EnvConfig:
    control_dt: float = 0.04          # 25 Hz
    horizon_s: float = 15.0
    action_scale: float = 0.02        # rad per unit action (all joints), unless action_scale_joints is set
    # per-joint scales (7 values). The relative target q + scale * a never catches up under the libfranka gains, so a
    # joint moves at ~(kp/kd) * scale * a rad/s: a uniform 0.02 gives the wrist 0.06-0.14 rad/s per unit action (a
    # 90-degree wrist turn takes 15-27 s at |a| = 1). The default equalizes all joints at ~0.5 rad/s per unit action.
    action_scale_joints: tuple = ROBOT.action_scale_joints     # Panda: (0.05, 0.05, 0.05, 0.06, 0.07, 0.1, 0.17)
    success_threshold: float = 0.001
    velocity_limit_scale: float = 1.0
    cost_coef: float = 2e-5           # c in Eq. 6 on normalized terms; ~0.06 per random 15 s episode
    nthread: int = 4
    chunk: int = 4                    # envs per work item for the simulation thread pool
    grip_deadband: float = 0.5        # |a7| below this keeps the previous gripper command
    # closed-gripper opening target (m/finger): -0.01 saturates the servo at the 35 N/finger cap for every part,
    # like a force-controlled Franka grasp (0.0 made the force scale with the part width)
    grip_close: float = -0.01
    fine_families: str = "gear+nut"   # stiff-contact physics (0.5 ms, PhysicsConfig) for these task families
    nut_turns: float = 0.7            # a nut succeeds only if it turned this share of its travel's turns (nut_turns.py)
    # nuts: threading a nut down from the bolt's top takes 6-9 turns, and the Piper's last joint turns 240 degrees, so
    # re-grasping takes ~9 s a turn. A nut also succeeds once threaded this many turns in an episode, earns this
    # reward per threaded turn (NutTurns.advance) and has this episode length
    nut_success_turns: float = 2.0
    nut_turn_reward: float = 0.25
    # pick-up tasks: reward lift_reward * (the rise of the part's height above its slot, capped at
    # movable_tray.LIFT_REWARD_HEIGHT, as a fraction of it) each step (potential-based: a part lowered again gives it back)
    lift_reward: float = 0.5
    nut_horizon_s: float = 30.0
    # the force the arm pushes with at its TCP, estimated from its joint torques as a real arm's momentum observer does
    # (kinematics.ArmDynamics): above this many newtons the episode ends as a safety failure (0: no limit), and each
    # step costs force_cost * (force / force_limit)^2 (pressing a part in with 20 N: ~0.16 * force_cost)
    force_limit: float = ROBOT.force_limit
    force_cost: float = 1e-3
    # reward lost by an episode that ends as a safety failure. Without it a safety failure ends the episode at the price
    # of a time-out (its step costs stop, it earns nothing), so a policy that rarely succeeds learns to end its
    # episodes early by pushing past force_limit (piper_mit50_realft, 2026-10-31: 85% safety failures)
    safety_penalty: float = 0.0
    # cost per control step of a held part's motion in the gripper: slip_cost x (its shift [mm] + its turn [deg]) while
    # the fingers are closed on it (GPU backends). Grasps that hold the part firmly keep a camera-less grasp lock right
    # and hold in other simulators (MuJoCo dropped the pegs this policy let pivot in MMP's fingers, 2026-11-01)
    slip_cost: float = 0.0
    # cost per control step of the TCP moving faster than tcp_speed_limit [m/s]: tcp_speed_cost x (speed / limit - 1)^2 above it
    # (0: none; GPU backends). The lift policies learned 65 cm/s, too fast for the real arm (piper_lift_tray_v6, 2026-11-02)
    tcp_speed_limit: float = 0.15
    tcp_speed_cost: float = 0.0
    # a force clamp, as a real arm's PC loop can apply to MIT-mode joint targets: each control step the joint targets'
    # lead on the joints shrinks so that its stiffness torque kp * (target - q) pushes the TCP with at most this many
    # newtons (0: none; GPU backends). Impacts (the arm's momentum) can still exceed it: force_limit catches those
    force_clamp: float = 0.0
    # ... only near contact (clamp_near_z > 0; else always): the TCP below this world z (the board's top is 0.009, the
    # trays' 0.024, the tallest parts 50 mm), the part within clamp_near_goal of its goal (assembly_distance), or the
    # last step's estimated TCP force above clamp_near_force. Poses and joint torques only, so a real arm's loop (synced
    # to the simulation) decides it alike
    clamp_near_z: float = 0.0
    clamp_near_goal: float = 0.04
    clamp_near_force: float = 5.0
    # the arm's PD damping capped at this (N m s / rad; 0: none): MIT mode takes kd <= 5 (piper_sdk JointMitCtrl; MMP)
    arm_kd_max: float = 0.0
    fine_sdf_initpoints: int = 20     # SDF contact search for those families
    fine_sdf_iterations: int = 5
    kit_tray: bool = False            # the kitting trays beside the board (kit_tray.py; PhysicsConfig.kit_tray)
    # the movable tray (movable_tray.py; PhysicsConfig.movable_tray): its pose per environment, set_states(..., tray=)
    movable_tray: bool = False


class TaskModel:
    def __init__(self, name, pcfg: PhysicsConfig, nthread):
        self.name = name
        self.model = mujoco.MjModel.from_xml_string(build_xml(name, pcfg))
        self.datas = [mujoco.MjData(self.model) for _ in range(nthread)]
        self.idx = Indices(self.model)
        self.fk = FrankaFK(self.model)
        t = TASKS[name]
        fpos, fquat = scene_pose(t.fixture_scene)
        self.fixture_pos, self.fixture_R = fpos, quat_to_mat(fquat)
        self.keypoints = np.asarray(t.keypoints)
        # assembled keypoints in world: part frame == part scene pose (a disassembly task's: its tray slot)
        ppos, pquat = goal_pose(t)
        self.goal_kp = ppos + self.keypoints @ quat_to_mat(pquat).T
        g = self.goal_kp[1] - self.goal_kp[0]
        self.goal_axis = g / np.linalg.norm(g)



def _parked_tray():
    from .movable_tray import PARKED
    return np.array([PARKED.x, PARKED.y, PARKED.yaw, PARKED.base_z])


def _tray_mocap(tray):
    """(k, 4) tray poses [x, y, yaw, base_z] -> (k, 7) mocap [pos, quat wxyz] (movable_tray.TrayPose: yaw about z)."""
    tray = np.asarray(tray, float)
    h = tray[:, 2] / 2
    return np.c_[tray[:, 0], tray[:, 1], tray[:, 3], np.cos(h), np.zeros(len(tray)), np.zeros(len(tray)), np.sin(h)]

class BatchedAssemblyEnv:
    def __init__(self, task_names, task_of_env, ecfg: EnvConfig | None = None, pcfg: PhysicsConfig | None = None):
        self.ecfg = ecfg or EnvConfig()
        self.pcfg = pcfg or PhysicsConfig(fine_families=self.ecfg.fine_families,
                                          fine_sdf_initpoints=self.ecfg.fine_sdf_initpoints,
                                          fine_sdf_iterations=self.ecfg.fine_sdf_iterations,
                                          kit_tray=self.ecfg.kit_tray, arm_kd_max=self.ecfg.arm_kd_max,
                                          movable_tray=self.ecfg.movable_tray)
        self.task_names = list(task_names)
        self.models = [TaskModel(n, self.pcfg, self.ecfg.nthread) for n in self.task_names]
        m0 = self.models[0].model
        self.nstate = mujoco.mj_stateSize(m0, STATE_SPEC)
        for tm in self.models:
            assert mujoco.mj_stateSize(tm.model, STATE_SPEC) == self.nstate and tm.model.nu == m0.nu
        self.idx = self.models[0].idx
        # physics substeps per control step, per task model (fine-feature tasks may use a smaller timestep)
        self.substeps_k = [int(round(self.ecfg.control_dt / tm.model.opt.timestep)) for tm in self.models]
        self.dt_k = np.array([s * tm.model.opt.timestep for s, tm in zip(self.substeps_k, self.models)])
        self.substeps = self.substeps_k[0]
        self.horizon = int(round(self.ecfg.horizon_s / self.ecfg.control_dt))
        self.nut_horizon = int(round(self.ecfg.nut_horizon_s / self.ecfg.control_dt))
        self.N = len(task_of_env)
        self.task = np.asarray(task_of_env, dtype=np.int64)
        self.state = np.zeros((self.N, self.nstate))
        self.prev_action = np.zeros((self.N, ARM_DOF + 1))
        self.grip_cmd = np.zeros(self.N)
        self.hist = np.zeros((self.N, HISTORY, PROPRIO_DIM), dtype=np.float32)
        self.t = np.zeros(self.N, dtype=np.int64)
        self.turns = NutTurns(task_names, self.task, self.ecfg.nut_turns)
        self.bayonet = Bayonet(task_names, self.task)
        self.dyn = ArmDynamics(self.models[0].model, self.models[0].fk)
        # Work queue over env chunks (mixed tasks) with per-thread, per-task MjData; mujoco.rollout
        # releases the GIL. Avoids per-task barriers and load imbalance of one pool call per task.
        self.pool = ThreadPoolExecutor(self.ecfg.nthread) if self.ecfg.nthread > 1 else None
        self._tls = threading.local()
        self.vlim = np.asarray(VELOCITY_LIMIT) * self.ecfg.velocity_limit_scale
        self.kp, self.tlim = np.asarray(ARM_KP), np.asarray(TORQUE_LIMIT)
        self.kd = np.minimum(ARM_KD, self.ecfg.arm_kd_max) if self.ecfg.arm_kd_max > 0 else np.asarray(ARM_KD)
        self.jlo, self.jhi = self.idx.jnt_range[:, 0], self.idx.jnt_range[:, 1]
        # state layout: [time, qpos(nq), qvel(nv)]
        nq = m0.nq
        self.sq = 1 + self.idx.arm_qpos
        self.sf = 1 + self.idx.finger_qpos
        self.sp = np.arange(1 + self.idx.part_qpos, 8 + self.idx.part_qpos)
        self.sqd = 1 + nq + self.idx.arm_dof
        self.spd = np.arange(1 + nq + self.idx.part_dof, 7 + nq + self.idx.part_dof)
        # the movable tray's pose per environment (a mocap body: not in STATE_SPEC's state; rollout's control input)
        self.tray = np.tile(_parked_tray(), (self.N, 1))
        self.mocap = m0.nmocap > 0
        # each environment's goal keypoints (a pick-up task's: its tray slot's, raised; set_states) and success tolerance
        self.pick = np.array([bool(TASKS[n].pick) for n in task_names])
        # a pick-up task succeeds after its part has stayed within tolerance of the goal this many steps in a row
        from .movable_tray import LIFT_HOLD_S
        self.hold_steps = int(np.ceil(LIFT_HOLD_S / self.ecfg.control_dt - 1e-9))
        self.hold = np.zeros(self.N, dtype=np.int64)
        self.lift_phi = np.zeros(self.N)                              # the lift reward's potential at the last step
        self.goal = np.stack([self.models[k].goal_kp for k in self.task])

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()

    def _work(self, item):
        k, ids, ctrl, out = item
        tm = self.models[k]
        datas = getattr(self._tls, "datas", None)
        if datas is None:
            datas = self._tls.datas = [mujoco.MjData(m.model) for m in self.models]
        n, S = len(ids), self.substeps_k[k]
        st = np.empty((n, S, self.nstate))
        sd = np.empty((n, S, tm.model.nsensordata))
        c, spec = ctrl[ids], mujoco.mjtState.mjSTATE_CTRL
        if self.mocap:                                  # the movable tray's pose with each step's controls
            c = np.c_[c, _tray_mocap(self.tray[ids])]
            spec = spec | mujoco.mjtState.mjSTATE_MOCAP_POS | mujoco.mjtState.mjSTATE_MOCAP_QUAT
        rollout.rollout([tm.model] * n, [datas[k]], np.ascontiguousarray(self.state[ids]),
                        np.ascontiguousarray(np.repeat(c[:, None, :], S, 1)), control_spec=int(spec),
                        nstep=S, skip_checks=True, state=st, sensordata=sd)
        # per-env summaries over the substeps (tasks may differ in substep count)
        qd_sub, q_sub = st[:, :, self.sqd], st[:, :, self.sq]
        out["final"][ids] = st[:, -1]
        out["viol"][ids] = (np.abs(qd_sub) > self.vlim).any(axis=(1, 2))
        out["tau"][ids] = np.clip(self.kp * (ctrl[ids, None, :ARM_DOF] - q_sub) - self.kd * qd_sub, -self.tlim, self.tlim).mean(1)

    # ------------------------------------------------------------- state helpers
    def set_states(self, env_ids, states, task_ids=None, tray=None):
        """tray: (k, 4) the movable tray's poses [x, y, yaw, base_z] (movable_tray.TrayPose; None: as the states hold it,
        or parked when they are banks' [time, qpos, qvel] states)."""
        env_ids = np.asarray(env_ids)
        if task_ids is not None:
            self.task[env_ids] = task_ids
        states = np.asarray(states, float)
        if states.shape[1] == self.nstate + 4:              # (banks with the tray's pose appended: [state, tray])
            tray = states[:, -4:] if tray is None else tray
            states = states[:, :-4]
        self.state[env_ids] = states
        self.tray[env_ids] = _parked_tray() if tray is None else np.asarray(tray, float).reshape(len(env_ids), 4)
        self.goal[env_ids] = np.stack([self.models[k].goal_kp for k in self.task[env_ids]])
        for k in np.unique(self.task[env_ids]):
            if self.pick[k]:
                from .movable_tray import lift_goal_keypoints
                ids = env_ids[self.task[env_ids] == k]
                self.goal[ids] = lift_goal_keypoints(TASKS[self.models[k].name].pick, self.tray[ids])
        self.state[env_ids, 0] = 0.0
        self.t[env_ids] = 0
        self.hold[env_ids] = 0
        self.lift_phi[env_ids] = self._lift_phi()[env_ids]
        self.prev_action[env_ids] = 0.0
        # latch starts consistent with the reset state: closed unless the fingers are (nearly) open
        self.grip_cmd[env_ids] = np.where(self.state[env_ids][:, self.sf].mean(1) > OPEN_LATCH, FINGER_OPEN,
                                          self.ecfg.grip_close)
        part = torch.as_tensor(self.state[env_ids][:, self.sp], dtype=torch.float32)
        self.turns.reset(torch.as_tensor(env_ids), part[:, :3], part[:, 3:], self.task[env_ids])
        self.bayonet.reset(torch.as_tensor(env_ids), part[:, :3], part[:, 3:], self.task[env_ids])
        prop = self._proprio(env_ids)
        self.hist[env_ids] = prop[:, None, :]

    def _fk(self, ids):
        q = self.state[ids][:, self.sq]
        return self.models[0].fk.forward(q)

    def _proprio(self, ids):
        s = self.state[ids]
        fk = self.models[0].fk.forward(s[:, self.sq])
        lin, ang = self.models[0].fk.tcp_twist(fk, s[:, self.sqd])
        quat = _mat_to_quat_batch(fk["tcp_R"])
        # sign relative to the gripper-down orientation (0,1,0,0): w >= 0 canonicalization flips sign
        # step to step exactly where the gripper operates (w ~ 0)
        quat *= np.where(quat[:, 1:2] < 0, -1.0, 1.0)
        prop = np.concatenate([fk["tcp_p"], quat, lin, ang, s[:, self.sq], s[:, self.sf], self.prev_action[ids]], 1)
        return prop.astype(np.float32)

    def observe(self):
        """Compact observation dict (numpy). Point clouds are built on the learner."""
        s = self.state
        fk = self.models[0].fk.forward(s[:, self.sq])
        return dict(proprio=self.hist.reshape(self.N, -1).copy(), task=self.task.copy(),
                    tcp_p=fk["tcp_p"].astype(np.float32), tcp_R=fk["tcp_R"].astype(np.float32),
                    part_p=s[:, self.sp[:3]].astype(np.float32),
                    part_q=s[:, self.sp[3:7]].astype(np.float32),
                    finger=s[:, self.sf].astype(np.float32),
                    **(dict(tray=self.tray.astype(np.float32)) if self.ecfg.movable_tray else {}))

    # ------------------------------------------------------------- dynamics
    def step(self, action):
        a = np.array(action, dtype=np.float64, copy=True)
        q = self.state[:, self.sq]
        ctrl = np.empty((self.N, ARM_DOF + 1))
        scale = np.asarray(self.ecfg.action_scale_joints, float) if len(self.ecfg.action_scale_joints) else self.ecfg.action_scale
        ctrl[:, :ARM_DOF] = np.clip(q + scale * a[:, :ARM_DOF], self.jlo, self.jhi)
        if self.ecfg.force_clamp > 0:         # the lead's stiffness torque mapped to at most force_clamp at the TCP (gpu/base.py)
            fk = self.models[0].fk.forward(q)
            Jt = np.cross(fk["axes"], fk["tcp_p"][:, None, :] - fk["origins"])           # (N, n, 3): J_v^T
            lead = ctrl[:, :ARM_DOF] - q
            JJ = np.einsum("nji,njk->nik", Jt, Jt) + 1e-6 * np.eye(3)
            f = np.linalg.norm(np.linalg.solve(JJ, np.einsum("nji,nj->ni", Jt, self.kp * lead)[..., None])[..., 0], axis=1)
            ctrl[:, :ARM_DOF] = q + lead * np.minimum(1.0, self.ecfg.force_clamp / np.maximum(f, 1e-9))[:, None]
        # gripper: deadband latch on the 1-D command (open above +g, close below -g, else hold)
        g = self.ecfg.grip_deadband
        self.grip_cmd = np.where(a[:, ARM_DOF] > g, FINGER_OPEN,
                                 np.where(a[:, ARM_DOF] < -g, self.ecfg.grip_close, self.grip_cmd))
        ctrl[:, ARM_DOF] = self.grip_cmd
        out = dict(final=np.empty((self.N, self.nstate)), viol=np.zeros(self.N, bool), tau=np.empty((self.N, ARM_DOF)))
        items = []
        chunk = max(self.ecfg.chunk, -(-self.N // (4 * max(self.ecfg.nthread, 1))))
        for k in range(len(self.models)):
            ids = np.nonzero(self.task == k)[0]
            if len(ids) == 0:
                continue
            if self.ecfg.nthread <= 1:
                items.append((k, ids, ctrl, out))
            else:
                items += [(k, c, ctrl, out) for c in np.array_split(ids, -(-len(ids) // chunk)) if len(c)]
        if self.ecfg.nthread <= 1:
            for it in items:
                self._work(it)
        else:
            list(self.pool.map(self._work, items))
        state_prev = self.state
        t_prev = self.state[:, 0].copy()
        self.state = out["final"].copy()
        self.t += 1
        vel_violation = out["viol"]
        # MuJoCo resets mjData (time -> 0) on divergence; detect it through time continuity
        reset_detected = np.abs(self.state[:, 0] - (t_prev + self.dt_k[self.task])) > 1e-6
        nonfinite = ~np.isfinite(self.state).all(1) | reset_detected
        # applied joint torques (clamped implicit PD), averaged over substeps
        cost = self.control_cost(a, self.state[:, self.sqd], out["tau"])
        d_asm = self.assembly_distance()
        if self.ecfg.force_limit > 0:
            f = lambda x: torch.as_tensor(np.nan_to_num(x), dtype=torch.float32)
            force = self.dyn.tcp_force(f(state_prev[:, self.sq]), f(state_prev[:, self.sqd]), f(self.state[:, self.sq]),
                                       f(self.state[:, self.sqd]), f(out["tau"]), self.ecfg.control_dt)
            vel_violation = vel_violation | (force > self.ecfg.force_limit).numpy()
            cost = cost + self.ecfg.force_cost * (force.numpy() / self.ecfg.force_limit) ** 2
        part = torch.as_tensor(np.nan_to_num(self.state[:, self.sp]), dtype=torch.float32)
        self.bayonet.update(part[:, :3], part[:, 3:])
        # a safety failure in the same step vetoes success ("no simultaneous safety failure"); a BNC plug pushed
        # through its socket's studs is one
        safety = vel_violation | nonfinite | self.bayonet.pushed().numpy()
        self.turns.update(part[:, :3], part[:, 3:])
        threaded = self.turns.advance().numpy()
        from .movable_tray import LIFT_TOLERANCE
        thr = np.where(self.pick[self.task], LIFT_TOLERANCE, self.ecfg.success_threshold)   # (a pick-up task: lifted)
        near = d_asm < thr
        # a pick-up task: every keypoint at least its goal's height less the tolerance (no lateral or upper bound), for
        # LIFT_HOLD_S in a row (NaN: not lifted)
        with np.errstate(invalid="ignore"):
            shortfall = self.lift_shortfall()
            lifted = shortfall < LIFT_TOLERANCE
        self.hold = np.where(lifted, self.hold + 1, 0)
        near = np.where(self.pick[self.task], self.hold >= self.hold_steps, near)
        seated = near & self.turns.ok().numpy() & self.bayonet.ok().numpy()
        # a pick-up task: a part lifted above LIFT_MAX_HEIGHT is a safety failure; the lift reward (EnvConfig.lift_reward)
        from .movable_tray import LIFT_HEIGHT, LIFT_MAX_HEIGHT
        with np.errstate(invalid="ignore"):
            safety = safety | (self.pick[self.task] & (LIFT_HEIGHT - shortfall > LIFT_MAX_HEIGHT))
        phi = self._lift_phi()
        lift = np.where(self.pick[self.task], phi - self.lift_phi, 0.0)
        self.lift_phi = phi
        success = (seated | self.turns.started(self.ecfg.nut_success_turns).numpy()) & ~safety
        nut = self.turns.nut_k[torch.as_tensor(self.task)].numpy()
        timeout = (self.t >= np.where(nut, self.nut_horizon, self.horizon)) & ~success & ~safety
        reward = success.astype(np.float64) - cost + self.ecfg.nut_turn_reward * threaded - self.ecfg.safety_penalty * safety \
            + self.ecfg.lift_reward * lift
        self.prev_action = a
        prop = self._proprio(np.arange(self.N))
        self.hist = np.concatenate([self.hist[:, 1:], prop[:, None]], 1)
        info = dict(success=success, safety=safety, timeout=timeout, d_asm=d_asm, cost=cost, unstable=nonfinite)
        return reward.astype(np.float32), success | safety | timeout, info

    def control_cost(self, a, qd, tau):
        """c * (||a||^2 + ||qd/qd_max||^2 + ||tau/tau_max||^2); normalization is a local choice."""
        return self.ecfg.cost_coef * ((a ** 2).sum(1) + ((qd / self.vlim) ** 2).sum(1) + ((tau / self.tlim) ** 2).sum(1))

    def _lift_phi(self):
        """The lift reward's potential: the part's height above its slot (its lowest keypoint's, relative to the slot's),
        clipped to [0, LIFT_REWARD_HEIGHT], as a fraction of LIFT_REWARD_HEIGHT (0 for NaN)."""
        from .movable_tray import LIFT_HEIGHT, LIFT_REWARD_HEIGHT
        return np.clip(np.nan_to_num(LIFT_HEIGHT - self.lift_shortfall(), nan=0.0), 0.0, LIFT_REWARD_HEIGHT) / LIFT_REWARD_HEIGHT

    def lift_shortfall(self):
        """How far the part's lowest keypoint (relative to its goal's) is below its goal keypoint's height (a pick-up
        task's success measure; negative: above)."""
        d = np.empty(self.N)
        pp, pq = self.state[:, self.sp[:3]], self.state[:, self.sp[3:7]]
        R = quat_to_mat(pq)
        for k, tm in enumerate(self.models):
            ids = np.nonzero(self.task == k)[0]
            if len(ids) == 0:
                continue
            kp = pp[ids, None, :] + np.einsum("nij,kj->nki", R[ids], tm.keypoints)
            d[ids] = (self.goal[ids, :, 2] - kp[:, :, 2]).max(1)
        return d

    def assembly_distance(self):
        d = np.empty(self.N)
        pp, pq = self.state[:, self.sp[:3]], self.state[:, self.sp[3:7]]
        R = quat_to_mat(pq)
        for k, tm in enumerate(self.models):
            ids = np.nonzero(self.task == k)[0]
            if len(ids) == 0:
                continue
            kp = pp[ids, None, :] + np.einsum("nij,kj->nki", R[ids], tm.keypoints)
            d[ids] = np.linalg.norm(kp - self.goal[ids], axis=2).max(1)
        return d


def _mat_to_quat_batch(R):
    """Rotation matrices (N,3,3) -> quaternions (N,4) wxyz with w >= 0 (Shepperd: largest-component pivot,
    exact also at 180-degree rotations, where the sign-from-antisymmetric-part shortcut fails)."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    c = np.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], 1)
    k = np.argmax(c, 1)
    s = np.sqrt(np.maximum(c[np.arange(len(R)), k], 1e-300)) * 2      # 4 * |q_k|
    q = np.empty((R.shape[0], 4))
    a21, a12, a02, a20, a10, a01 = R[:, 2, 1], R[:, 1, 2], R[:, 0, 2], R[:, 2, 0], R[:, 1, 0], R[:, 0, 1]
    cand = {0: (s / 4, (a21 - a12) / s, (a02 - a20) / s, (a10 - a01) / s),
            1: ((a21 - a12) / s, s / 4, (a01 + a10) / s, (a02 + a20) / s),
            2: ((a02 - a20) / s, (a01 + a10) / s, s / 4, (a12 + a21) / s),
            3: ((a10 - a01) / s, (a02 + a20) / s, (a12 + a21) / s, s / 4)}
    for j, comps in cand.items():
        m = k == j
        if m.any():
            q[m] = np.stack([x[m] for x in comps], 1)
    return q * np.where(q[:, :1] < 0, -1.0, 1.0)
