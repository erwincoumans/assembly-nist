"""Vectorized forward kinematics of the robot's arm (numpy), read from the compiled MuJoCo model (the Panda's or the
Piper's chain of revolute z joints, robot_spec.py).

Computes TCP pose and twist from post-step qpos/qvel exactly (no lagging sensor data).
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch

from .robot import ARM_DOF, quat_to_mat


class FrankaFK:
    def __init__(self, m: mujoco.MjModel):
        names = [f"link{i}" for i in range(1, ARM_DOF + 1)] + ["hand"]
        self.body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
        self.pos = np.array([m.body_pos[b] for b in self.body])          # in parent frame
        self.rot = quat_to_mat(np.array([m.body_quat[b] for b in self.body]))
        base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link0")
        self.base_pos = m.body_pos[base].copy()
        self.base_rot = quat_to_mat(m.body_quat[base])
        tcp = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.tcp_pos = m.site_pos[tcp].copy()
        for b in self.body[:ARM_DOF]:
            j = m.body_jntadr[b]
            assert np.allclose(m.jnt_axis[j], [0, 0, 1]) and np.allclose(m.jnt_pos[j], 0)
        lf = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_finger")
        self.finger_pos = m.body_pos[lf].copy()  # in hand frame

    def forward(self, q):
        """q: (N,n) -> dict with joint origins/axes (N,n,3), hand R/p, tcp pos/R (n arm joints)."""
        N = q.shape[0]
        R = np.broadcast_to(self.base_rot, (N, 3, 3)).copy()
        p = np.broadcast_to(self.base_pos, (N, 3)).copy()
        origins, axes = np.empty((N, ARM_DOF, 3)), np.empty((N, ARM_DOF, 3))
        for i in range(ARM_DOF + 1):
            p = p + np.einsum("nij,j->ni", R, self.pos[i])
            R = R @ self.rot[i]
            if i < ARM_DOF:
                c, s = np.cos(q[:, i]), np.sin(q[:, i])
                Rz = np.zeros((N, 3, 3)); Rz[:, 0, 0] = c; Rz[:, 0, 1] = -s; Rz[:, 1, 0] = s; Rz[:, 1, 1] = c
                Rz[:, 2, 2] = 1
                origins[:, i] = p; axes[:, i] = R[:, :, 2]
                R = R @ Rz
        tcp = p + np.einsum("nij,j->ni", R, self.tcp_pos)
        return dict(origins=origins, axes=axes, hand_R=R, hand_p=p, tcp_p=tcp, tcp_R=R)

    def tcp_twist(self, fk, qd):
        """Linear and angular velocity of the TCP in the world/base frame. qd: (N,n)."""
        w = np.einsum("nij,ni->nj", fk["axes"], qd)
        lin = np.einsum("ni,nij->nj", qd, np.cross(fk["axes"], fk["tcp_p"][:, None, :] - fk["origins"]))
        return lin, w


class ArmDynamics:
    """The arm's joint-space inertia M(q) (torch, batched; its links' inertias, the hand and fingers lumped into the last
    at their closed positions, and the joints' armature), and from it the force the arm pushes with at its TCP, as a
    real arm's momentum observer estimates it from its joint torques: the external torque
    tau_ext = d(M(q) qd)/dt - tau + damping qd over a control step (gravity compensated, Coriolis neglected), and the
    force f at the TCP that best explains it, J_v^T f = tau_ext in the least squares (contacts at the fingertips: their
    moments about the TCP are small, and the last joint's, turning a nut, has no TCP force; a full wrench (f, m) is
    ill-conditioned at the wrist's singularity, where large opposite f and m explain small torques)."""

    def __init__(self, m: mujoco.MjModel, fk: FrankaFK, device="cpu"):
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        n, arm = ARM_DOF, fk.body[:ARM_DOF]
        mass, first, about = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3, 3))
        for b in range(1, m.nbody):
            a = b
            while a and a not in arm:
                a = m.body_parentid[a]
            if not a:
                continue
            i, Ra = arm.index(a), d.xmat[a].reshape(3, 3)
            c = Ra.T @ (d.xipos[b] - d.xpos[a])
            Rb = Ra.T @ d.ximat[b].reshape(3, 3)
            mb = m.body_mass[b]
            mass[i] += mb
            first[i] += mb * c
            about[i] += Rb @ np.diag(m.body_inertia[b]) @ Rb.T + mb * (c @ c * np.eye(3) - np.outer(c, c))
        com = first / mass[:, None]
        inertia = about - mass[:, None, None] * (np.einsum("ni,ni->n", com, com)[:, None, None] * np.eye(3)
                                                 - np.einsum("ni,nj->nij", com, com))
        dofs = [m.jnt_dofadr[m.body_jntadr[b]] for b in arm]
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.pos, self.rot, self.base_pos, self.base_rot, self.tcp_pos = (
            f(fk.pos), f(fk.rot), f(fk.base_pos), f(fk.base_rot), f(fk.tcp_pos))
        self.mass, self.com, self.inertia = f(mass), f(com), f(inertia)
        self.armature, self.damping = f(m.dof_armature[dofs]), f(m.dof_damping[dofs])
        self.lower = torch.tril(torch.ones(n, n, device=device))         # link i moves with joints j <= i
        # (torch.linalg loads lazily, and its first calls from several threads at once fail: GPU environments step
        # in a thread pool)
        torch.linalg.solve(torch.eye(3, device=device)[None], torch.ones(1, 3, 1, device=device))

    def inertia_matrix(self, q):
        """M(q) (N, n, n), and the joint origins and axes (N, n, 3) and the TCP position (N, 3)."""
        N, n = q.shape
        R, p = self.base_rot.expand(N, 3, 3), self.base_pos.expand(N, 3)
        c, s = torch.cos(q), torch.sin(q)
        O, A, C, I = [], [], [], []
        for i in range(n):
            p = p + R @ self.pos[i]
            R = R @ self.rot[i]
            O.append(p); A.append(R[:, :, 2])
            x, y = R[:, :, 0], R[:, :, 1]
            R = torch.stack([c[:, i, None] * x + s[:, i, None] * y, c[:, i, None] * y - s[:, i, None] * x, R[:, :, 2]], 2)
            C.append(p + R @ self.com[i]); I.append(R @ self.inertia[i] @ R.transpose(1, 2))
        tcp = p + R @ self.pos[n] + R @ self.rot[n] @ self.tcp_pos                     # the hand, then its TCP
        O, A, C, I = torch.stack(O, 1), torch.stack(A, 1), torch.stack(C, 1), torch.stack(I, 1)
        lever = C[:, :, None] - O[:, None]                                       # (N, link i, joint j, 3)
        Jv = torch.cross(A[:, None].expand_as(lever), lever, dim=3) * self.lower[:, :, None]
        Jw = A[:, None] * self.lower[:, :, None]
        M = torch.einsum("i,nijk,nilk->njl", self.mass, Jv, Jv) + torch.einsum("nijk,nikm,nilm->njl", Jw, I, Jw)
        return M + torch.diag(self.armature), O, A, tcp

    def tcp_force(self, q0, qd0, q1, qd1, tau, dt, damping=1e-6):
        """The external force at the TCP (N,) over a control step from (q0, qd0) to (q1, qd1) with mean joint torque tau."""
        M0 = self.inertia_matrix(q0)[0]
        M1, O, A, tcp = self.inertia_matrix(q1)
        mom = lambda M, qd: (M @ qd[:, :, None])[:, :, 0]
        ext = (mom(M1, qd1) - mom(M0, qd0)) / dt - tau + self.damping * 0.5 * (qd0 + qd1)
        Jv = torch.cross(A, tcp[:, None] - O, dim=2)                            # (N, n, 3): J_v^T
        f = torch.linalg.solve(Jv.transpose(1, 2) @ Jv + damping * torch.eye(3, device=q0.device),
                               Jv.transpose(1, 2) @ ext[:, :, None])[:, :, 0]
        return f.norm(dim=1)
