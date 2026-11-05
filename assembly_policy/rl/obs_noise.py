"""Perception errors on the policy's observed poses, for a real setup where the board and the parts are found by
camera (ArUco): per episode a constant calibration error of the fixture (the board's or tray's pose: a rigid shift and
a yaw about the fixture's points) and of the part (a shift and a tilt), and per control step a small jitter of the
part's pose. The simulation is untouched: only what the policy sees moves (its part pose, and its fixture points
through PointTables' fix_off).

At scale 1 (each scales with it):
  - fixture: x, y uniform +-FIX_XY, z +-FIX_Z, yaw +-FIX_YAW
  - part: each axis uniform +-PART_POS, a rotation about a random axis uniform +-PART_ROT
  - each step: the part's position Gaussian STEP_POS per axis, its rotation STEP_ROT about a random axis

Profile "real" (the real cell, 2026-10-31; its perception from the peer session's pipeline: ArUco tags and
FoundationPose seen by the ZED on the gripper, flips rejected, parts at rest frozen at their mean pose): every step
the policy gets each part's pose. Seen by the camera (not held, more than OCCLUDE from the TCP), it is the sighting
below. Hidden (held, or closer: the fingers hide it or it leaves the image), the user's choice: the simulation's pose
with the same errors plus a jitter per step (HIDDEN_POS per axis, HIDDEN_ROT about a random axis), standing in for
what the real cell will estimate then. Profile "real_lock": as seen, but a hidden part keeps its last sighting, and
a held one follows the gripper by the grasp: the part relative to the TCP when the fingers closed on it (a part that
slips in the fingers is not seen to slip); released and clear of the fingers, it is seen again. Profile
"real_held" (2026-11-01, what the real cell can give: the wrist camera sees an unheld peg up to the grasp, not a held
one in the fingers): as "real_lock", but a part not held is seen at any distance from the TCP. Profile
"real_start": the camera finds each part once, at the episode's start, and never again (held, by the grasp;
released, a part stays where it was last believed). The sizes, at scale 1:
  - the arm: its kinematic model vs the board ~5 mm (1 sigma, measured) after the joint offsets' calibration, changing
    with its pose: a per-episode Gaussian ARM_SIGMA per axis (clipped at 2.5 sigma) plus a drift (Ornstein-Uhlenbeck,
    DRIFT_SIGMA, time constant DRIFT_TAU steps). The board and trays (calibrated once, in the world) are seen off by
    it. The camera rides on the arm, so a fresh sighting of a part relative to the gripper is not; a stale one (hidden,
    frozen) is off by the arm's error since it was taken
  - the sighting: a constant bias per episode, each axis uniform +-REAL_PART_POS, a rotation uniform +-REAL_PART_ROT
    (tag poses 2-3 mm / 3 deg; the pipeline freezes parts at rest, so no jitter)
  - the fixture (board, tray): as above (FIX_XY, FIX_Z, FIX_YAW), plus the arm's error
A grasp starts when the fingers stop (within GRIP_STILL per step) between GRIP_MIN and 3 mm short of open with the
believed part within GRIP_REACH of the TCP, and ends when they open GRIP_RELEASE past that width or close on nothing. A
curriculum (train --track-anneal; "real_lock", "real_start") keeps a share track_p of the episodes tracked: their part
seen every step, held or not (with the same errors).
"""
from __future__ import annotations

import math

import torch

FIX_XY, FIX_Z, FIX_YAW = 0.002, 0.001, math.radians(1.0)
PART_POS, PART_ROT = 0.0015, math.radians(2.0)
STEP_POS, STEP_ROT = 0.0005, math.radians(0.5)
REAL_PART_POS, REAL_PART_ROT = 0.0025, math.radians(3.0)
ARM_SIGMA = (0.004, 0.004, 0.002)
DRIFT_SIGMA, DRIFT_TAU = 0.002, 25.0
GRIP_MIN, GRIP_STILL, GRIP_REACH, GRIP_RELEASE = 0.0008, 0.0002, 0.05, 0.002   # per finger [m]
OCCLUDE = 0.12
HIDDEN_POS, HIDDEN_ROT = 0.001, math.radians(1.0)
PROFILES = ("basic", "real", "real_lock", "real_start", "real_held")


def _axis_angle_quat(axis, angle):
    """(B, 3) unit axes, (B,) angles -> (B, 4) wxyz."""
    h = 0.5 * angle
    return torch.cat([torch.cos(h)[:, None], axis * torch.sin(h)[:, None]], 1)


def _random_rotation(n, max_angle, gen, device, gaussian=False):
    axis = torch.randn(n, 3, generator=gen, device=device)
    axis = axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-9)
    u = torch.randn(n, generator=gen, device=device) if gaussian else \
        2 * torch.rand(n, generator=gen, device=device) - 1
    return _axis_angle_quat(axis, u * max_angle)


def _quat_mul(a, b):
    aw, ax, ay, az = a.unbind(1)
    bw, bx, by, bz = b.unbind(1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], 1)


class ObsNoise:
    def __init__(self, n, scale=1.0, device="cpu", seed=0, profile="basic"):
        if profile not in PROFILES:
            raise ValueError(f"obs noise profile {profile!r}: one of {PROFILES}")
        self.n, self.scale, self.dev, self.real = n, scale, torch.device(device), profile != "basic"
        self.resight = profile in ("real", "real_lock", "real_held")       # (the camera sees parts not held)
        self.near = profile == "real_held"                                 # (... at any distance from the TCP)
        self.always = profile == "real"                                    # (hidden parts: the simulation's pose)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed + 9173)
        self.fix_off = torch.zeros(n, 4, device=self.dev)       # dx, dy, dz, yaw
        self.part_dp = torch.zeros(n, 3, device=self.dev)
        self.part_dq = torch.zeros(n, 4, device=self.dev)
        self.part_dq[:, 0] = 1.0
        if self.real:
            self.arm = torch.zeros(n, 3, device=self.dev)            # per-episode arm error + its drift
            self.drift = torch.zeros(n, 3, device=self.dev)
            self.fresh = torch.ones(n, dtype=torch.bool, device=self.dev)
            self.belief = torch.zeros(n, 7, device=self.dev)         # the part's believed pose (p, wxyz)
            self.held = torch.zeros(n, dtype=torch.bool, device=self.dev)
            self.grasp_p = torch.zeros(n, 3, device=self.dev)        # the part in the TCP's frame since the grasp
            self.grasp_R = torch.eye(3, device=self.dev).repeat(n, 1, 1)
            self.finger = torch.zeros(n, device=self.dev)
            self.grasp_f = torch.zeros(n, device=self.dev)               # the fingers' opening when they grasped
            self.track_p = 0.0                                           # the share of episodes still tracked (curriculum)
            self.tracked = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.reset()

    def _u(self, *shape):
        return 2 * torch.rand(*shape, generator=self.gen, device=self.dev) - 1

    def reset(self, ids=None):
        """New calibration errors for these environments (all: None)."""
        ids = torch.arange(self.n, device=self.dev) if ids is None else torch.as_tensor(ids, device=self.dev).long()
        k, s = len(ids), self.scale
        if k == 0:
            return
        self.fix_off[ids] = self._u(k, 4) * torch.tensor([FIX_XY, FIX_XY, FIX_Z, FIX_YAW], device=self.dev) * s
        pos, rot = (REAL_PART_POS, REAL_PART_ROT) if self.real else (PART_POS, PART_ROT)
        self.part_dp[ids] = self._u(k, 3) * pos * s
        self.part_dq[ids] = _random_rotation(k, rot * s, self.gen, self.dev)
        if self.real:
            sig = torch.tensor(ARM_SIGMA, device=self.dev)
            self.arm[ids] = (torch.randn(k, 3, generator=self.gen, device=self.dev) * sig).clamp(-2.5 * sig, 2.5 * sig) * s
            self.drift[ids] = torch.randn(k, 3, generator=self.gen, device=self.dev) * DRIFT_SIGMA * s
            self.fresh[ids] = True
            self.held[ids] = False
            self.tracked[ids] = (torch.rand(k, generator=self.gen, device=self.dev) < getattr(self, "track_p", 0.0)) | self.always

    def __call__(self, ob, ids=None):
        """ob (train._obs's dict, of all environments or of `ids`): its part pose perturbed, fix_off added. With the
        real profile (which also reads ob's tcp_p, tcp_R, finger) a call for all environments is a control step: it
        sights new episodes' parts, tracks grasps and moves the drift; a call for some (a finished episode's last
        observation) reads their current belief."""
        if self.real:
            return self._real(ob, ids)
        sel = (lambda x: x) if ids is None else (lambda x: x[torch.as_tensor(ids, device=self.dev).long()])
        k, s = ob["part_p"].shape[0], self.scale
        jitter_p = torch.randn(k, 3, generator=self.gen, device=self.dev) * STEP_POS * s
        jitter_q = _random_rotation(k, STEP_ROT * s, self.gen, self.dev, gaussian=True)
        ob["part_p"] = ob["part_p"] + sel(self.part_dp) + jitter_p
        ob["part_q"] = _quat_mul(ob["part_q"], _quat_mul(sel(self.part_dq), jitter_q))
        ob["fix_off"] = sel(self.fix_off).clone()
        return ob

    def _real(self, ob, ids=None):
        from ..sim.gpu.base import mat_to_quat
        from ..sim.robot import FINGER_OPEN
        from .obs import quat_to_mat_torch
        idx = torch.arange(self.n, device=self.dev) if ids is None else torch.as_tensor(ids, device=self.dev).long()
        tcp_p, tcp_R = ob["tcp_p"].float(), ob["tcp_R"].float()
        if ids is None:
            s, n, dev = self.scale, self.n, self.dev
            a = math.exp(-1.0 / DRIFT_TAU)
            self.drift = a * self.drift + math.sqrt(1 - a * a) * DRIFT_SIGMA * s * torch.randn(n, 3, generator=self.gen, device=dev)
            arm = self.arm + self.drift
            # the camera rides on the gripper: a sighting is the part relative to the arm at that moment, so the arm's
            # error then cancels (the belief keeps it out: the camera's world is the arm's minus its error); a stale
            # belief is off by the arm's error since. Sighted: new episodes, tracked episodes, and ("real") parts
            # not held and not hidden by the gripper (within OCCLUDE of the TCP: the last sighting stays)
            seen = torch.cat([ob["part_p"] + self.part_dp - arm, _quat_mul(ob["part_q"], self.part_dq)], 1)
            look = self.fresh | self.tracked
            if self.resight:
                look = look | (~self.held & (self.near | ((ob["part_p"].float() - tcp_p).norm(dim=1) > OCCLUDE)))
            self.belief = torch.where(look[:, None], seen, self.belief)
            believed_p = self.belief[:, :3] + arm
            f = ob["finger"].float().mean(1)
            still = ((f - self.finger).abs() < GRIP_STILL) | self.fresh
            near = (believed_p - tcp_p).norm(dim=1) < GRIP_REACH
            # a grasp starts when the fingers stop on the part, and lasts until they open GRIP_RELEASE past their
            # width then (or close on nothing): settling fingers must not drop and re-lock it at another offset
            grasp = ~self.held & (f > GRIP_MIN) & (f < FINGER_OPEN - 0.003) & still & near
            self.grasp_f = torch.where(grasp, f, self.grasp_f)
            held = grasp | (self.held & (f > GRIP_MIN) & (f < self.grasp_f + GRIP_RELEASE))
            Rt = tcp_R.transpose(1, 2)
            self.grasp_p = torch.where(grasp[:, None], (Rt @ (believed_p - tcp_p)[:, :, None])[:, :, 0], self.grasp_p)
            self.grasp_R = torch.where(grasp[:, None, None], Rt @ quat_to_mat_torch(self.belief[:, 3:]), self.grasp_R)
            self.held, self.finger, self.fresh[:] = held, f, False
        arm = (self.arm + self.drift)[idx]
        held = self.held[idx]
        p = tcp_p + (tcp_R @ self.grasp_p[idx][:, :, None])[:, :, 0]
        q = mat_to_quat(tcp_R @ self.grasp_R[idx])
        derived = torch.cat([p - arm, q], 1)
        belief = torch.where((held & ~self.tracked[idx])[:, None], derived, self.belief[idx])   # (tracked: the camera's)
        if ids is None:
            self.belief = belief                                         # (a released part stays where it was)
        ob["part_p"], ob["part_q"] = (belief[:, :3] + arm).clone(), belief[:, 3:].clone()
        if self.always:                                                  # (hidden: the simulation's pose, jittered)
            k, s = len(idx), self.scale
            hidden = held | ((ob["part_p"] - tcp_p).norm(dim=1) < OCCLUDE)
            jitter_p = torch.randn(k, 3, generator=self.gen, device=self.dev) * HIDDEN_POS * s
            jitter_q = _random_rotation(k, HIDDEN_ROT * s, self.gen, self.dev, gaussian=True)
            ob["part_p"] = torch.where(hidden[:, None], ob["part_p"] + jitter_p, ob["part_p"])
            ob["part_q"] = torch.where(hidden[:, None], _quat_mul(ob["part_q"], jitter_q), ob["part_q"])
        ob["fix_off"] = self.fix_off[idx].clone()
        ob["fix_off"][:, :3] += arm
        return ob
