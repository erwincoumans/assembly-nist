"""The trained policy as a controller for a real arm. Per control step (the policy's control_dt, 25 Hz): the measured
joints, joint speeds and finger openings and the perceived part pose in; the arm's joint targets and the gripper's
command out, as the simulation's environment computes them (sim/gpu/base.py step()): the targets q + the action's
scale x the action, within the joint limits; the gripper's command latched open or closed by the action's last
component past the deadband. The proprio history and the previous action are kept here as the environment keeps them.

Joints are the model's (the simulation's); a real arm's calibrated joint offsets are added before. Poses are in the
simulation's world (the nominal board's frame; perception.py maps a tracker's poses there). The targets' lead is
clamped to the policy's force_clamp at the TCP by the joint controller (the real arm's MIT loop), as in training.

Set the robot and layout ($ASSEMBLENIST_ROBOT, $ASSEMBLENIST_LAYOUT) before importing this module.
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch

from ..evaluate import TorchPolicy, env_config
from ..sim.env import HISTORY, OPEN_LATCH, _mat_to_quat_batch
from ..sim.kinematics import FrankaFK
from ..sim.layout import LAYOUT
from ..sim.robot import ARM_DOF, FINGER_OPEN, Indices, quat_to_mat
from ..sim.scene import PhysicsConfig, build_xml
from ..sim.tasks import TASKS, goal_pose


class PolicyRunner:
    def __init__(self, ckpt, task, device="cpu", deterministic=True):
        """ckpt: a training checkpoint; task: one of its tasks. deterministic: the action distribution's mean (else a
        sample, as the simulation's evaluations)."""
        self.pol = TorchPolicy(ckpt, [task], device, deterministic=deterministic)
        if self.pol.args.get("layout", "nominal") != LAYOUT:
            raise ValueError(f"{ckpt} was trained in layout {self.pol.args.get('layout')!r}, not {LAYOUT!r}")
        self.cfg = env_config(self.pol.args, nthread=1)
        self.task, self.dev = task, device
        self.model = mujoco.MjModel.from_xml_string(build_xml(task, PhysicsConfig(kit_tray=self.cfg.kit_tray,
                                                                                  movable_tray=self.cfg.movable_tray)))
        self.fk = FrankaFK(self.model)
        rng = Indices(self.model).jnt_range
        self.jlo, self.jhi = rng[:, 0], rng[:, 1]
        self.scale = np.asarray(self.cfg.action_scale_joints if len(self.cfg.action_scale_joints) else
                                [self.cfg.action_scale] * ARM_DOF)
        t = TASKS[task]
        self.keypoints = np.asarray(t.keypoints)
        gp, gq = goal_pose(t)
        self.goal_kp = gp + self.keypoints @ quat_to_mat(gq).T
        self.hist = None
        # the movable tray (sim/movable_tray.py): its pose [x, y, yaw, base_z] in the simulation's world, as perceived (set_tray, or
        # act's tray). A pick-up task ("<task>-lift") needs it: its goal is its slot raised LIFT_HEIGHT, and the observation shows it
        self.pick = t.pick
        self.tray = None
        self.lift_hold = 0

    def set_tray(self, tray):
        """The movable tray's pose (4,): [x, y, yaw, base_z] in the simulation's world (movable_tray.TrayPose)."""
        self.tray = np.asarray(tray, float).reshape(4)
        if self.pick:
            from ..sim.movable_tray import lift_goal_keypoints
            self.goal_kp = lift_goal_keypoints(self.pick, self.tray[None])[0]

    # ------------------------------------------------------------------ the simulation's proprio
    def tcp(self, q):
        """(p, R) of the TCP (the fingertips' centre) at model joints q."""
        fk = self.fk.forward(np.asarray(q, float)[None])
        return fk["tcp_p"][0], fk["tcp_R"][0]

    def proprio(self, q, qd, finger):
        """One proprio frame (sim/env.py _proprio): the TCP's pose and twist, the joints, the fingers, the last action."""
        q, qd, finger = (np.asarray(v, float) for v in (q, qd, finger))
        fk = self.fk.forward(q[None])
        lin, ang = self.fk.tcp_twist(fk, qd[None])
        quat = _mat_to_quat_batch(fk["tcp_R"])
        quat *= np.where(quat[:, 1:2] < 0, -1.0, 1.0)
        return np.concatenate([fk["tcp_p"][0], quat[0], lin[0], ang[0], q, finger, self.prev_action]).astype(np.float32)

    def reset(self, q, qd, finger):
        """A new episode from the measured state: the history filled with it, no previous action, the gripper's command
        open when the fingers are (nearly) open, else closed (sim/env.py set_states)."""
        self.prev_action = np.zeros(ARM_DOF + 1)
        self.grip_cmd = FINGER_OPEN if np.mean(finger) > OPEN_LATCH else self.cfg.grip_close
        self.hist = np.repeat(self.proprio(q, qd, finger)[None], HISTORY, 0)
        self.fresh, self.steps = True, 0
        self.lift_hold = 0
        self.h = self.pol.model.init_h(1, self.dev) if self.pol.student else None   # (a distilled student's memory)

    @torch.no_grad()
    def act(self, q, qd, finger, part_p, part_q, fix_off=None, held=False, tray=None):
        """One control step. q, qd (ARM_DOF,): model joints and their speeds; finger (2,): each finger's opening [m];
        part_p (3,), part_q (4, wxyz): the part's perceived pose; fix_off (4,): the fixture's perceived offset from its
        nominal pose (dx, dy, dz, yaw; None: none); held: the perception's grasp flag (a distilled student's input); tray (4,): the
        movable tray's perceived pose (set_tray; a pick-up task needs it, at least once). Returns (joint targets (ARM_DOF,), the gripper's command (each
        finger's opening [m]; negative: squeeze), the action (ARM_DOF + 1,))."""
        if self.hist is None:
            raise RuntimeError("reset() first")
        if tray is not None:
            self.set_tray(tray)
        if self.pick and self.tray is None:
            raise RuntimeError(f"{self.task} picks from the movable tray: its pose first (set_tray, or act's tray)")
        if not self.fresh:                              # the frame after the previous step (it holds that action)
            self.hist = np.concatenate([self.hist[1:], self.proprio(q, qd, finger)[None]])
        self.fresh = False
        p = self.pol
        f = lambda v: torch.as_tensor(np.asarray(v, np.float32)[None], device=self.dev)
        tcp_p, tcp_R = self.tcp(q)
        pts = p.pts(p.remap[torch.zeros(1, dtype=torch.long, device=self.dev)], f(tcp_p), f(tcp_R), f(part_p), f(part_q),
                    f(finger), None if fix_off is None else f(fix_off), None if self.tray is None else f(self.tray))
        if p.student:
            mean, self.h = p.model.step(pts, f(self.hist.reshape(-1)), f([float(held)]), self.h)
            dist = torch.distributions.Normal(mean, p.model.std().expand_as(mean))
        else:
            dist = p.model.dist(pts, f(self.hist.reshape(-1)))
        a = (dist.mean if p.deterministic else dist.sample())[0].cpu().numpy().astype(float)
        target = np.clip(np.asarray(q, float) + self.scale * a[:ARM_DOF], self.jlo, self.jhi)
        g = self.cfg.grip_deadband
        self.grip_cmd = FINGER_OPEN if a[ARM_DOF] > g else self.cfg.grip_close if a[ARM_DOF] < -g else self.grip_cmd
        self.prev_action = a
        self.steps += 1
        return target, self.grip_cmd, a

    def lift_shortfall(self, part_p, part_q):
        """A pick-up task's: how far [m] the part's lowest keypoint is below its goal (the training's success: under
        movable_tray.LIFT_TOLERANCE for LIFT_HOLD_S, env.py)."""
        kp = np.asarray(part_p) + self.keypoints @ quat_to_mat(np.asarray(part_q, float)).T
        return float(np.max(self.goal_kp[:, 2] - kp[:, 2]))

    def fixture_offset(self, correction):
        """The observation's fixture offset (fix_off: dx, dy, dz, yaw; obs_noise.py's) for where the board really is: correction (4x4)
        maps the simulation's board (the layout's calibration) to where the board is now, in the simulation's world. The fixture's
        points are shown turned by its yaw about their centre and shifted, as training perturbs them (by up to 2 mm and 1 deg: the
        policy finds the rest by contact). A pick-up task's target moves with its tray instead: None."""
        if self.pick:
            return None
        C = np.asarray(correction, float)
        p = self.pol
        c = p.pts.fix_c[int(p.remap[0])].cpu().numpy().astype(float)
        d = C[:3, :3] @ c + C[:3, 3] - c
        return np.array([d[0], d[1], d[2], np.arctan2(C[1, 0], C[0, 0])])

    def lift_height(self, part_p, part_q):
        """A pick-up task's: the part's lowest keypoint's height [m] above where it is in its slot (LIFT_HEIGHT - lift_shortfall)."""
        from ..sim.movable_tray import LIFT_HEIGHT
        return LIFT_HEIGHT - self.lift_shortfall(part_p, part_q)

    def too_high(self, part_p, part_q):
        """A pick-up task's safety limit, as training's: the part more than LIFT_MAX_HEIGHT above its slot."""
        from ..sim.movable_tray import LIFT_MAX_HEIGHT
        return self.lift_height(part_p, part_q) > LIFT_MAX_HEIGHT

    def lifted(self, part_p, part_q):
        """Call once per control step: whether a pick-up task has succeeded as in training (the part within LIFT_TOLERANCE
        below its goal for LIFT_HOLD_S)."""
        from ..sim.movable_tray import LIFT_HOLD_S, LIFT_TOLERANCE
        self.lift_hold = self.lift_hold + 1 if self.lift_shortfall(part_p, part_q) < LIFT_TOLERANCE else 0
        return self.lift_hold * self.cfg.control_dt >= LIFT_HOLD_S

    def assembly_distance(self, part_p, part_q):
        """The largest distance [m] of the part's keypoints from their assembled places (success: < success_threshold)."""
        kp = np.asarray(part_p) + self.keypoints @ quat_to_mat(np.asarray(part_q, float)).T
        return float(np.linalg.norm(kp - self.goal_kp, axis=1).max())
