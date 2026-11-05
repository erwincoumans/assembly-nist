"""The in-hand pose estimator: a GRU over the arm's signals since the part was last seen that corrects the prior a
camera-less tracker would give (the part where it was last seen; held, moving with the gripper by the grasp locked when
the fingers closed), in the gripper's (TCP) frame.

Per step the input (features()): the prior's pose and the believed goal relative to the TCP, the proprio frame, the
arm's joint torques and targets' lead, the gripper command, the perception's grasp flag, the time since the sighting
and the task. Output: the prior corrected by a translation (OUT_POS per unit) and a rotation (OUT_ROT rad per unit, a
rotation vector in the TCP's frame, applied before the prior's rotation).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..rl.obs import quat_to_mat_torch

OUT_POS, OUT_ROT = 0.01, 0.1
# the points whose distance the fit minimizes: the part's frame origin, 2 cm up its axis, and 1 cm out along x and y
# (the rotation about the axis: rectangular pegs, gears)
POINTS = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), (0.01, 0.0, 0.0), (-0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, -0.01, 0.0))


def rot6(R):
    """(..., 3, 3) -> (..., 6): the first two columns."""
    return torch.cat([R[..., :, 0], R[..., :, 1]], -1)


def exp_so3(w):
    """(..., 3) rotation vectors -> (..., 3, 3) (Rodrigues)."""
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    k = w / th
    K = torch.zeros(w.shape[:-1] + (3, 3), device=w.device, dtype=w.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, device=w.device, dtype=w.dtype) + s * K + (1 - c) * K @ K


def relative(tcp_p, tcp_R, p, q_or_R):
    """A pose in the world -> in the TCP's frame: (p 3, R 3x3)."""
    R = q_or_R if q_or_R.shape[-1] == 3 else quat_to_mat_torch(q_or_R)
    Rt = tcp_R.transpose(-1, -2)
    return (Rt @ (p - tcp_p)[..., None])[..., 0], Rt @ R


class InHandEstimator(nn.Module):
    def __init__(self, in_dim, hidden=256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ELU())
        self.gru = nn.GRU(hidden, hidden)
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 6))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)      # (starts as the prior)
        self.register_buffer("mean", torch.zeros(in_dim))
        self.register_buffer("std", torch.ones(in_dim))

    def forward(self, x, reset, h=None):
        """x (T, B, in_dim); reset (T, B): the hidden state restarts there (a sighting, a new episode); h (1, B, H).
        Returns (T, B, 6) and the last hidden state."""
        z = self.inp((x - self.mean) / self.std)
        outs = []
        h = torch.zeros(1, x.shape[1], self.gru.hidden_size, device=x.device) if h is None else h
        for t in range(x.shape[0]):
            h = h * (1 - reset[t].float())[None, :, None]
            o, h = self.gru(z[t:t + 1], h)
            outs.append(o)
        return self.out(torch.cat(outs)), h

    @staticmethod
    def apply(out, prior_p, prior_R):
        """The prior (TCP frame) corrected by the output."""
        return prior_p + OUT_POS * out[..., :3], exp_so3(OUT_ROT * out[..., 3:6]) @ prior_R
