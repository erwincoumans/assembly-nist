"""Was a BNC plug turned through its bayonet, or pushed through the socket's studs? And is it locked? The success test
compares the keypoints only, which lie on the plug's axis, so a plug forced straight down its socket, or left unlocked,
counts as assembled.

The plug's slots pass the socket's two studs only at a quarter turn from its assembled (locked) pose; once below the
studs it turns back along the J-slots' ramps into their locking pockets while it drops the last 1.5 mm. From the
overlap of the plug's and the socket's SDF grids over the plug's height h above its assembled pose and its turn phi
about the vertical from it (degrees, modulo 180: two studs): free at any turn above 7 mm; between 1.5 and 6 mm only in
the entry slot, 90 +- 8; below 1.5 mm along the ramp from 90 at 1.5 mm to the pocket, 0 to 40, at the bottom (turning
the other way, 90 to 180, is blocked).

Bayonet flags, per environment of a bayonet task with its plug over the socket (within RADIUS of its axis), a plug off
that path: in the stud band (RAMP_TOP to BAND_TOP) more than ENTRY_TOL from the entry slot, below it on the blocked side
(RAMP_SIDE: MMP's contacts do not resolve the ramps' thin ledges, and a plug in the entry slot drops to the bottom
unturned; it then turns into the pocket there), or more than FLOOR below the assembled pose (through the socket's
floor). A step that leaves the path is a push through the studs (a safety failure), and a plug succeeds only
locked (in the pocket at the bottom) with no step off the path in its episode. A trained policy without this check
pushed half its BNC plugs past the studs at a locked turn (peaks of 70-90 N) and left two thirds unlocked.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .robot import quat_to_mat
from .tasks import TASKS, scene_pose

BAYONETS = ("BNC",)
RADIUS = 0.0025
BAND_TOP, RAMP_TOP = 0.0055, 0.0015     # the plug at a locked turn rests on the studs at 6.8 mm
ENTRY_TOL = 15.0                        # degrees
RAMP_SIDE = (-10.0, 100.0)              # the turns below the studs on the J-slots' side, from the pocket to the entry
LOCKED = (-10.0, 45.0)                  # the pocket's turns at the bottom (0 to 40 free)
LOCKED_HEIGHT = 0.001
FLOOR = 0.001


def path_turn(h):
    """The bayonet path's turn (degrees, modulo 180) at height h above the assembled pose [m]: the entry slot's 90 down
    to RAMP_TOP, then the ramp to 20 (the middle of the pocket) at the bottom."""
    xp = torch if torch.is_tensor(h) else np
    return xp.where(h >= RAMP_TOP, 90.0, 20.0 + 70.0 * xp.clip(h, 0.0, RAMP_TOP) / RAMP_TOP)


def locked(task_name, part_pos, part_quat):
    """One plug (numpy, its position and wxyz quaternion): over its socket and locked."""
    b = Bayonet([task_name], np.zeros(1, np.int64))
    f = lambda x: torch.as_tensor(np.asarray(x, np.float32)[None])
    b.reset(torch.arange(1), f(part_pos), f(part_quat))
    return bool(b.is_locked[0])


class Bayonet:
    def __init__(self, task_names, task_of_env, device="cpu"):
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        names = list(task_names)
        goal = [scene_pose(TASKS[n].part_scene) for n in names]
        self.dev = device
        self.bayonet_k = torch.as_tensor([n in BAYONETS for n in names], device=device)
        self.goal_k = f([g[0] for g in goal])
        self.goal_q = f([g[1] for g in goal])
        self.axis_k = f([quat_to_mat(np.asarray(g[1]))[:, 2] for g in goal])
        self.task = torch.as_tensor(np.asarray(task_of_env), device=device).clone()
        n = len(self.task)
        self.off = torch.zeros(n, dtype=torch.bool, device=device)        # off the path now
        self.left = torch.zeros(n, dtype=torch.bool, device=device)       # off the path at some step or at the start
        self.pushed_now = torch.zeros(n, dtype=torch.bool, device=device)
        self.is_locked = torch.zeros(n, dtype=torch.bool, device=device)

    def reset(self, ids, part_p, part_q, task_ids=None):
        """Episodes of envs `ids` start (their parts at part_p, part_q (wxyz), one row per id; their tasks)."""
        if task_ids is not None:
            self.task[ids] = torch.as_tensor(np.asarray(task_ids), device=self.dev)
        self._measure(part_p, part_q, ids)
        self.left[ids] = self.off[ids]
        self.pushed_now[ids] = False

    def update(self, part_p, part_q):
        """After a step: the parts' poses (all envs)."""
        was = self.off.clone()
        self._measure(part_p, part_q, slice(None))
        self.pushed_now = self.off & ~was
        self.left |= self.off

    def _measure(self, part_p, part_q, sel):
        k = self.task[sel]
        axis, g = self.axis_k[k], self.goal_q[k]
        # the turn about the axis of q goal^-1
        w = (part_q * g).sum(1)
        v = g[:, :1] * part_q[:, 1:] - part_q[:, :1] * g[:, 1:] - torch.cross(part_q[:, 1:], g[:, 1:], dim=1)
        phi = torch.remainder(torch.rad2deg(2.0 * torch.atan2((v * axis).sum(1), w)), 180.0)
        d = part_p - self.goal_k[k]
        h = (d * axis).sum(1)
        over = self.bayonet_k[k] & ((d - h[:, None] * axis).norm(dim=1) < RADIUS)
        diff = lambda a, b: (torch.remainder(a - b + 90.0, 180.0) - 90.0).abs()
        band = (h >= RAMP_TOP) & (h < BAND_TOP) & (diff(phi, 90.0) > ENTRY_TOL)
        lo, hi = RAMP_SIDE
        ramp = (h < RAMP_TOP) & (diff(phi, 0.5 * (lo + hi)) > 0.5 * (hi - lo))
        self.off[sel] = over & (band | ramp | (h < -FLOOR))
        lo, hi = LOCKED
        pocket = diff(phi, 0.5 * (lo + hi)) <= 0.5 * (hi - lo)
        self.is_locked[sel] = over & (h < LOCKED_HEIGHT) & (h >= -FLOOR) & pocket

    def pushed(self):
        """Per env: its plug left the bayonet's path in this step (forced through the studs)."""
        return self.pushed_now

    def ok(self):
        """Per env: not a bayonet, or locked without leaving the path in its episode."""
        return ~self.bayonet_k[self.task] | (self.is_locked & ~self.left)
