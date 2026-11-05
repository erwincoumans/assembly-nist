"""Did a nut turn onto its bolt, or was it pushed over the threads? The success test of the nut tasks compares the
keypoints only, so a nut forced down its bolt counts as assembled. NutTurns accumulates each nut's rotation about
its bolt's axis while it is on the bolt (its origin within RADIUS of the axis, between the goal and the bolt's top)
and its travel down the thread since it first got on; a nut that travelled half a pitch or more must have turned at
least `ratio` of the turns that travel takes (one per pitch). Threading nuts turn 0.9-1.0 of them, pushed ones
0.0-0.05 (sim/gpu/mmp_env, a trained policy). A nut's threaded turns, min(turns, travel / pitch), drive the nut tasks'
progress reward (advance) and their success after a few turns (started).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .robot import quat_to_mat
from .tasks import TASKS, scene_pose
from .threads import THREADS

RADIUS = 0.002


class NutTurns:
    def __init__(self, task_names, task_of_env, ratio, device="cpu"):
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        names = list(task_names)
        nut = [TASKS[n].family == "nut" for n in names]
        goal = [scene_pose(TASKS[n].part_scene) for n in names]
        self.ratio, self.dev = ratio, device
        # per task: a nut?, its assembled position, the bolt's axis, pitch and thread length
        self.nut_k = torch.as_tensor(nut, device=device)
        self.goal_k = f([g[0] for g in goal])
        self.axis_k = f([quat_to_mat(np.asarray(g[1]))[:, 2] for g in goal])
        self.pitch_k = f([THREADS[n][0] if k else 1.0 for n, k in zip(names, nut)])
        self.length_k = f([THREADS[n][4] - THREADS[n][3] if k else 0.0 for n, k in zip(names, nut)])
        self.task = torch.as_tensor(np.asarray(task_of_env), device=device).clone()
        n = len(self.task)
        self.turn = torch.zeros(n, device=device)
        self.entry = torch.full((n,), float("nan"), device=device)
        self.prev = torch.zeros(n, 4, device=device)
        self.h = torch.zeros(n, device=device)
        self.progress = torch.zeros(n, device=device)

    def reset(self, ids, part_p, part_q, task_ids=None):
        """Episodes of envs `ids` start (their parts at part_p, part_q (wxyz), one row per id; their tasks)."""
        if task_ids is not None:
            self.task[ids] = torch.as_tensor(np.asarray(task_ids), device=self.dev)
        self.turn[ids] = 0.0
        self.entry[ids] = float("nan")
        self.prev[ids] = part_q
        self.progress[ids] = 0.0
        self.update(part_p, part_q, ids)

    def update(self, part_p, part_q, ids=None):
        """After a step: the parts' poses (all envs, or those of ids)."""
        sel = slice(None) if ids is None else ids
        k = self.task[sel]
        q, prev, axis = part_q, self.prev[sel], self.axis_k[k]
        w = (q * prev).sum(1)                                    # q prev^-1: its scalar and vector parts
        v = prev[:, :1] * q[:, 1:] - q[:, :1] * prev[:, 1:] - torch.cross(q[:, 1:], prev[:, 1:], dim=1)
        ang = 2.0 * torch.atan2((v * axis).sum(1), w)
        ang = torch.remainder(ang + math.pi, 2 * math.pi) - math.pi
        d = part_p - self.goal_k[k]
        h = (d * axis).sum(1)
        radial = (d - h[:, None] * axis).norm(dim=1)
        on = self.nut_k[k] & (radial < RADIUS) & (h > -0.001) & (h < self.length_k[k])
        entry = self.entry[sel]
        self.entry[sel] = torch.where(on & torch.isnan(entry), h, entry)
        self.turn[sel] = self.turn[sel] + torch.where(on, ang, torch.zeros_like(ang))
        self.h[sel] = h
        self.prev[sel] = q

    def ok(self):
        """Per env: not a nut, or turned enough for its travel down the thread."""
        nut = self.nut_k[self.task]
        if self.ratio <= 0:
            return torch.ones_like(nut)
        need = torch.nan_to_num(self.entry - self.h, nan=0.0).clamp(min=0.0) / self.pitch_k[self.task]
        return ~nut | (need < 0.5) | (self.turn.abs() / (2 * math.pi) >= self.ratio * need)

    def threaded(self):
        """Per env: the turns a nut threaded on since its episode started (both turned and travelled), else 0."""
        travel = torch.nan_to_num(self.entry - self.h, nan=0.0).clamp(min=0.0) / self.pitch_k[self.task]
        return torch.where(self.nut_k[self.task], torch.minimum(self.turn.abs() / (2 * math.pi), travel),
                           torch.zeros_like(travel))

    def advance(self):
        """Per env: the threaded turns gained since the last call (negative when unscrewed)."""
        now = self.threaded()
        gain = now - self.progress
        self.progress = now
        return gain

    def started(self, turns):
        """Per env: a nut threaded on at least `turns` turns in its episode (and turned enough for its travel)."""
        travel = torch.nan_to_num(self.entry - self.h, nan=0.0).clamp(min=0.0) / self.pitch_k[self.task]
        return self.nut_k[self.task] & (turns > 0) & (travel >= turns) & self.ok()
