"""SuperMimic's policy update (arXiv:2610.28480, Eq. 2-3) for the assembly tasks: backpropagation through imagined
rollouts of the world model, from the engine environments' current states, with a critic bootstrap.

  J = sum_t gamma^t W_t r_t + gamma^H W_H V(o_H),   W_t+1 = W_t (1 - p_end,t)
The actor ascends J through the model (its weights fixed here), the observations (the point clouds and the
proprioception history are functions of the model's state) and the critic's value of the last state; the critic is
fitted to TD(lambda) targets of the same rollouts.

The environment's reward (sim/env.py) is made differentiable, as the paper's analytic reward heads:
  success     1 once, when the keypoints are within the tolerance (or a nut threaded nut_success_turns turns):
              p_succ = sigmoid((tol - d_asm) / --succ-tau), the nut's sigmoid((travel - turns) / 0.1 turn); it ends the
              episode (p_end), vetoed by a safety failure
  nut thread  nut_turn_reward x the threaded turns gained (sim/nut_turns.py, in torch: the nut's turn about the bolt
              while on it, and its travel down the thread)
  costs       the control cost (actions, joint speeds, torques) and force_cost (the TCP force estimate)
  safety      a safety failure ends the episode without success: p_fail, the learned safety head's probability
              (online.SafetyHead; without it, sigmoid((force - limit) / --force-tau) of the model's force estimate)
  shaping     optional (--shaping c): potential-based, c (gamma Phi(s') - Phi(s)), Phi = -d_asm / 5 cm, in the actor's
              objective only (its gradient points the part at its goal from anywhere; the critic learns the unshaped
              value, whose gradient would otherwise cancel it at the horizon)
The gripper's command is a latch (open above the deadband, close below its negative, else hold): its gradient is
straight-through a soft latch.
"""
from __future__ import annotations

import math

import torch

from ..sim.gpu.base import ARM_Q, ARM_V, FINGER_Q, PART_P, PART_QUAT, mat_to_quat
from ..sim.nut_turns import RADIUS
from ..sim.scene import ARM_KD, ARM_KP, TORQUE_LIMIT
from .backend import to_mujoco
from .model import NA, S


class DiffImagination:
    def __init__(self, trainer, o):
        self.tr, self.o = trainer, o
        env = trainer.real.env
        self.env, self.frames, self.wm = env, trainer.frames, trainer.wm
        f = lambda x: torch.as_tensor(x, dtype=torch.float32, device=trainer.dev)
        self.kp, self.kd, self.tlim = f(ARM_KP), f(ARM_KD), f(TORQUE_LIMIT)
        self.nt = env.turns                                    # (its per-task constants)
        e = trainer.ecfg
        self.e = e
        actor = trainer.model.actor
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=o.actor_lr, betas=(0.9, 0.95))
        self.critic_opt = torch.optim.Adam(trainer.model.critic.parameters(), lr=o.critic_lr)

    # ------------------------------------------------------------- observation
    def obs(self, s, hist, task):
        qpos, _ = to_mujoco(self.frames, s, task)
        fk = self.env.fk.forward(qpos[:, ARM_Q])
        pts = self.tr.pts(task, fk["tcp_p"], fk["tcp_R"], qpos[:, PART_P], qpos[:, PART_QUAT], qpos[:, FINGER_Q])
        return pts, hist.reshape(hist.shape[0], -1)

    def proprio(self, s, act, task):
        """base.py GpuAssemblyEnv._proprio of model states (the previous action: act)."""
        qpos, qvel = to_mujoco(self.frames, s, task)
        fk = self.env.fk.forward(qpos[:, ARM_Q])
        lin, ang = self.env.fk.tcp_twist(fk, qvel[:, ARM_V])
        quat = mat_to_quat(fk["tcp_R"])
        quat = quat * torch.where(quat[:, 1:2] < 0, -1.0, 1.0)
        return torch.cat([fk["tcp_p"], quat, lin, ang, qpos[:, ARM_Q], qpos[:, FINGER_Q], act], 1)

    # ------------------------------------------------------------- dynamics
    def step(self, s, a, task):
        """The world model's step with the gripper latch's gradient straight through a soft latch."""
        fr, wm = self.frames, self.wm
        x = fr.features(s, a, task)
        _, g_hard = fr.act(s, a)
        g0 = s[:, S["g"]][:, 0]
        k = 1.0 / 0.1
        p_open = torch.sigmoid((a[:, NA] - fr.deadband) * k)
        p_close = torch.sigmoid((-a[:, NA] - fr.deadband) * k)
        g_soft = g0 + p_open * (fr.grip_open - g0) + p_close * (fr.grip_close - g0)
        g = g_hard + g_soft - g_soft.detach()
        d = wm.net((x - wm.inp.mean) / wm.inp.std) * wm.out.std + wm.out.mean + wm.prior(s)
        return fr.integrate(s, d, g)

    # ------------------------------------------------------------- reward
    def nut_update(self, ns, part_p, part_q, task):
        """sim/nut_turns.NutTurns.update / threaded / advance / started / ok, functional (differentiable in the pose;
        whether the nut is on its bolt is not)."""
        nt = self.nt
        turn, entry, prev, progress = ns
        k = task
        axis, nut, pitch = nt.axis_k[k], nt.nut_k[k], nt.pitch_k[k]
        q = part_q
        w = (q * prev).sum(1)
        v = prev[:, :1] * q[:, 1:] - q[:, :1] * prev[:, 1:] - torch.cross(q[:, 1:], prev[:, 1:], dim=1)
        ang = 2.0 * torch.atan2((v * axis).sum(1), w)
        ang = torch.remainder(ang + math.pi, 2 * math.pi) - math.pi
        dp = part_p - nt.goal_k[k]
        h = (dp * axis).sum(1)
        radial = (dp - h[:, None] * axis).norm(dim=1)
        on = (nut & (radial < RADIUS) & (h > -0.001) & (h < nt.length_k[k])).detach()
        entry = torch.where(on & torch.isnan(entry), h.detach(), entry)
        turn = turn + torch.where(on, ang, torch.zeros_like(ang))
        has = ~torch.isnan(entry)
        travel = torch.where(has, torch.nan_to_num(entry) - h, torch.zeros_like(h)).clamp(min=0.0) / pitch
        threaded = torch.where(nut, torch.minimum(turn.abs() / (2 * math.pi), travel), torch.zeros_like(h))
        gain = threaded - progress
        need = travel.detach()
        ok = ~nut | (need < 0.5) | (turn.detach().abs() / (2 * math.pi) >= nt.ratio * need)
        return (turn, entry, q, threaded), gain, travel, ok

    def reward(self, s0, s1, a, task, ns):
        e, fr = self.e, self.frames
        qpos0, qvel0 = to_mujoco(fr, s0, task)
        qpos1, qvel1 = to_mujoco(fr, s1, task)
        q0, qd0, q1, qd1 = qpos0[:, ARM_Q], qvel0[:, ARM_V], qpos1[:, ARM_Q], qvel1[:, ARM_V]
        ctrl = torch.minimum(torch.maximum(q0 + self.env.scale * a[:, :NA], self.env.jlo[:NA]), self.env.jhi[:NA])
        pd = lambda q, qd: torch.minimum(torch.maximum(self.kp * (ctrl - q) - self.kd * qd, -self.tlim), self.tlim)
        tau = 0.5 * (pd(q0, qd0) + pd(q1, qd1))
        force = self.env.dyn.tcp_force(q0, qd0, q1, qd1, tau, e.control_dt)
        cost = e.cost_coef * ((a ** 2).sum(1) + ((qd1 / self.env.vlim) ** 2).sum(1) + ((tau / self.tlim) ** 2).sum(1))
        if e.force_limit > 0:
            cost = cost + e.force_cost * (force / e.force_limit) ** 2
        if self.o.safety_head:          # (the learned head: the engine's failures happen inside the control step)
            p_fail = torch.sigmoid(self.tr.safety(s0, a, task))
        else:
            p_fail = torch.sigmoid((force - e.force_limit) / self.o.force_tau) if e.force_limit > 0 \
                else torch.zeros_like(force)
            over = (qd1.abs() / self.env.vlim).amax(1)
            p_fail = 1 - (1 - p_fail) * (1 - torch.sigmoid((over - 1) / 0.05))
        d = fr.d_asm(s1, task)
        ns, gain, travel, ok = self.nut_update(ns, qpos1[:, PART_P], qpos1[:, PART_QUAT], task)
        p_seat = torch.sigmoid((e.success_threshold - d) / self.o.succ_tau) * ok
        p_nut = self.nt.nut_k[task] * torch.sigmoid((travel - e.nut_success_turns) / 0.1) * ok
        p_succ = (1 - (1 - p_seat) * (1 - p_nut)) * (1 - p_fail)
        r = p_succ + e.nut_turn_reward * gain - cost
        shape = self.o.shaping * (self.tr.a.gamma * -d + fr.d_asm(s0, task)) / 0.05 if self.o.shaping > 0 \
            else torch.zeros_like(r)
        return r, shape, p_succ, p_fail, ns, d

    # ------------------------------------------------------------- the update
    def update(self):
        tr, o, a = self.tr, self.o, self.tr.a
        env, model = self.env, tr.model
        N = min(o.imag_envs, env.N)
        ids = torch.randperm(env.N, device=tr.dev)[:N]
        task = tr.wm_task[ids]
        with torch.no_grad():
            x = torch.cat([env.backend.qpos, env.backend.qvel, env.grip_cmd[:, None]], 1)[ids]
            s = self.frames.from_mujoco(torch.nan_to_num(x), task)
            hist = env.hist[ids].clone()
            nt = env.turns
            ns = (nt.turn[ids].clone(), nt.entry[ids].clone(), nt.prev[ids].clone(), nt.progress[ids].clone())
        frozen = list(self.wm.parameters()) + list(tr.safety.parameters())
        for p in frozen:
            p.requires_grad_(False)
        H, gamma, lam = a.steps, a.gamma, a.lam
        W = torch.ones(N, device=tr.dev)
        J = torch.zeros(N, device=tr.dev)
        disc = 1.0
        obs, rews, ends = [], [], []
        stats = dict(p_succ=0.0, p_fail=0.0, d_mm=0.0)
        for t in range(H):
            pts, prop = self.obs(s, hist, task)
            obs.append((pts.detach(), prop.detach()))
            mu = model.actor(pts, model.norm(prop))
            act = mu + o.explore_std * torch.randn_like(mu)
            s1 = self.step(s, act, task)
            r, shape, p_succ, p_fail, ns, d = self.reward(s, s1, act, task, ns)
            # (the shaping enters the actor's objective only: a critic of the shaped return, V + d / 5 cm, would
            # cancel its gradient at the horizon - potential-based shaping leaves the optimum unchanged)
            J = J + disc * W * (r + shape)
            if t == 0:
                d0 = d.detach()
            p_end = (p_succ + p_fail).clamp(max=1.0)
            rews.append(r.detach()); ends.append(p_end.detach())
            W = W * (1 - p_end)
            disc *= gamma
            hist = torch.cat([hist[:, 1:], self.proprio(s1, act, task)[:, None]], 1)
            s = s1
            stats["p_succ"] += p_succ.detach().mean() / H; stats["p_fail"] += p_fail.detach().mean() / H
            stats["d_mm"] += d.detach().median() * 1e3 / H
        pts, prop = self.obs(s, hist, task)
        obs.append((pts.detach(), prop.detach()))
        vH = model.critic(pts, model.norm(prop)).squeeze(-1)
        J = J + disc * W * vH
        loss = -(J / H).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        actor = list(model.actor.parameters())
        bad = sum(int(not torch.isfinite(p.grad).all()) for p in actor if p.grad is not None)
        if bad == 0:
            for p in actor:
                if p.grad is not None:
                    p.grad.clamp_(-o.grad_elem, o.grad_elem)
            gn = float(torch.nn.utils.clip_grad_norm_(actor, 1.0))
            self.actor_opt.step()
        else:
            gn = float("nan")
        for p in frozen:
            p.requires_grad_(True)
        for p in model.critic.parameters():
            p.grad = None
        # the critic: TD(lambda) targets of the rollout
        with torch.no_grad():
            V = torch.stack([model.critic(p_, model.norm(q_)).squeeze(-1) for p_, q_ in obs])     # (H + 1, N)
            G = torch.empty(H, N, device=tr.dev)
            nxt = V[H]
            for t in range(H - 1, -1, -1):
                nxt = rews[t] + gamma * (1 - ends[t]) * ((1 - lam) * V[t + 1] + lam * nxt)
                G[t] = nxt
        P = torch.cat([p_ for p_, _ in obs[:H]]); Q = torch.cat([q_ for _, q_ in obs[:H]]); G = G.reshape(-1)
        B = len(G)
        vl = 0.0
        for _ in range(o.critic_epochs):
            perm = torch.randperm(B, device=tr.dev)
            for i in range(o.critic_minibatches):
                idx = perm[i * B // o.critic_minibatches:(i + 1) * B // o.critic_minibatches]
                v = model.critic(P[idx], model.norm(Q[idx])).squeeze(-1)
                l = ((v - G[idx]) ** 2).mean()
                self.critic_opt.zero_grad(set_to_none=True)
                l.backward()
                torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0)
                self.critic_opt.step()
                vl += l.item() / (o.critic_epochs * o.critic_minibatches)
        tr.transitions += N * H
        stats = {k: float(v) for k, v in stats.items()}
        stats["d_gain_mm"] = float((d0 - d.detach()).median()) * 1e3      # (imagined progress toward the goal)
        return dict(J=float(J.mean().detach()), actor_loss=float(loss.detach()), actor_grad=gn, nonfinite=bad,
                    critic_loss=vl, v_mean=float(V.mean()), W_H=float(W.mean().detach()), **stats)
