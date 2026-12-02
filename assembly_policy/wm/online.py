"""SuperMimic-style training (arXiv:2610.28480) of the assembly policy: it learns inside a world model (model.py) that
is refit online on an engine's transitions under the current policy, instead of in a model fitted once.

Each iteration:
  1. the engine's environments (--backend, e.g. mmp) step --real-steps control steps with the current policy (sampled
     actions); the transitions go to a replay buffer, and the finished episodes update the success-guided sampler (they
     are also the training success reported);
  2. the world model takes --wm-steps gradient steps on k-step windows of the buffer (fit.py's loss);
  3. the imagined environments (the model as their backend, wm/backend.py) are set to the engine environments' current
     states - physics, episode clocks, proprioception histories, the nut-thread and bayonet trackers - and the policy
     rolls out --steps imagined steps from there (episodes that end in imagination restart from reset-bank entries);
  4. the policy is updated on the imagined rollouts: PPO (--algo ppo: the online loop), or by backpropagation through
     them with a critic bootstrap (--algo bptt: SuperMimic; wm/bptt.py, which rolls out from the engine environments'
     states itself, differentiably, and acts in the engine with the policy's mean plus --explore-std noise).
The first --warmup iterations only collect and fit (the initial policy acts in the engine). The engine runs
--real-steps / --steps of the control steps PPO in the engine would (with as many environments).

python -m assembly_policy.wm.online --robot piper --run-dir runs/sm_piper/online --backend mmp --backend-kw '{...}' \\
    --tasks Gs+Gm+Gl+N8+N12+N16 --envs 8192 --gpus 0 --kit-tray --bank-dir data/banks_piper_tray

The options of assembly_policy.train apply (the policy, PPO, the environments, checkpoints and their background
evaluations in --backend); the ones below are this loop's.
"""
from __future__ import annotations

import os
import sys

if "--robot" in sys.argv[:-1]:      # (as train.py: the simulation modules' robot, before they load)
    os.environ["ASSEMBLENIST_ROBOT"] = sys.argv[sys.argv.index("--robot") + 1]
if "--layout" in sys.argv[:-1]:
    os.environ["ASSEMBLENIST_LAYOUT"] = sys.argv[sys.argv.index("--layout") + 1]

import argparse
import json
import time

import mujoco
import numpy as np
import torch

from ..sim.gpu.base import NQ, NV, PART_P
from ..sim.resets import FAMILIES
from ..sim.robot_spec import ROBOT
from ..sim.scene import build_xml
from ..train import Trainer, parse
from .model import NA, STATE_DIM, S, TaskFrames, WorldModel


def online_args(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--algo", default="ppo", choices=("ppo", "bptt"), help="the policy update on the imagined rollouts")
    # bptt (wm/bptt.py)
    ap.add_argument("--imag-envs", type=int, default=4096, help="bptt: imagined rollouts per iteration")
    ap.add_argument("--explore-std", type=float, default=0.3, help="bptt: action noise (engine and imagination)")
    ap.add_argument("--actor-lr", type=float, default=2e-4)
    ap.add_argument("--critic-lr", type=float, default=2e-4)
    ap.add_argument("--critic-epochs", type=int, default=5)
    ap.add_argument("--critic-minibatches", type=int, default=4)
    ap.add_argument("--succ-tau", type=float, default=2.5e-4, help="bptt: soft success, sigmoid width [m]")
    ap.add_argument("--force-tau", type=float, default=5.0, help="bptt: soft force-limit failure, sigmoid width [N]")
    ap.add_argument("--shaping", type=float, default=0.0, help="bptt: potential-based shaping, Phi = -d_asm / 5 cm")
    ap.add_argument("--grad-elem", type=float, default=0.1, help="bptt: element-wise clip of the actor's gradient")
    ap.add_argument("--real-steps", type=int, default=4, help="engine control steps per iteration (all environments)")
    ap.add_argument("--warmup", type=int, default=100, help="iterations of collecting and fitting only")
    ap.add_argument("--buffer", type=int, default=750, help="replay buffer: the last this many steps of every environment")
    ap.add_argument("--wm-steps", type=int, default=10, help="world-model gradient steps per iteration")
    ap.add_argument("--wm-warmup-steps", type=int, default=50, help="... per warm-up iteration")
    ap.add_argument("--wm-batch", type=int, default=2048, help="windows per world-model step")
    ap.add_argument("--wm-k", type=int, default=4, help="autoregressive window of the fit")
    ap.add_argument("--wm-lr", type=float, default=3e-4)
    ap.add_argument("--wm-hidden", default="1024,1024,1024")
    ap.add_argument("--wm-features", default="geo2", choices=("base", "geo", "geo2", "geo3"))
    ap.add_argument("--wm-init", default="", help="start the world model from this fit.py model (same tasks, features)")
    ap.add_argument("--wm-frozen", type=int, default=0, help="never refit the world model (the control: --wm-init's)")
    ap.add_argument("--renorm-every", type=int, default=250,
                    help="refit the world model's normalizers to the buffer every this many iterations (compensated: "
                         "the model's function is unchanged), up to --renorm-until; and at iteration 5 and the warm-up's "
                         "end (a model from scratch)")
    ap.add_argument("--renorm-until", type=int, default=2000)
    ap.add_argument("--safety-head", type=int, default=1,
                    help="imagined safety failures drawn from the learned safety head (SafetyHead; bptt: its probability)")
    return ap.parse_known_args(argv)


def sane(x):
    """Engine states (..., NQ + NV + 1) that are finite and not blown up (fit.py load: parts beyond 2 m, 5 m/s or
    200 rad/s)."""
    v0 = NQ + NA + 2
    return (torch.isfinite(x).all(-1) & (x[..., PART_P].abs() < 2).all(-1)
            & (x[..., v0:v0 + 3].norm(dim=-1) < 5) & (x[..., v0 + 3:v0 + 6].norm(dim=-1) < 200))


class Replay:
    """The engine's transitions as model states: a ring over the last `cap` control steps of every environment."""

    def __init__(self, cap, n_envs, device):
        self.cap, self.N, self.dev = cap, n_envs, device
        self.pre = torch.zeros(cap, n_envs, STATE_DIM, device=device)
        self.post = torch.zeros(cap, n_envs, STATE_DIM, device=device)
        self.act = torch.zeros(cap, n_envs, ROBOT.act_dim, device=device)
        self.cont = torch.zeros(cap, n_envs, dtype=torch.bool, device=device)   # the episode goes on after it
        self.ok = torch.zeros(cap, n_envs, dtype=torch.bool, device=device)     # both states sane
        self.unsafe = torch.zeros(cap, n_envs, dtype=torch.bool, device=device) # it ended in a safety failure
        self.head, self.size = 0, 0
        self._pos = None

    def add(self, pre, act, post, done, ok, unsafe):
        c = self.head
        self.pre[c], self.act[c], self.post[c], self.cont[c], self.ok[c] = pre, act, post, ~done, ok
        self.unsafe[c] = unsafe
        self.head, self.size = (c + 1) % self.cap, min(self.size + 1, self.cap)
        self._pos = None

    def transitions(self, n, gen, rho=0.25):
        """n single transitions for the safety head: pre-states, actions, environments, labels (ended unsafe) and
        weights; a share rho are unsafe ones (if the buffer has any), weighted so that the weighted mean is the
        buffer's mean (the head's probabilities stay calibrated)."""
        if self._pos is None:
            m = self.ok & self.unsafe
            self._pos = m[:self.size].nonzero() if self.size < self.cap else m.nonzero()
            n_ok = int(self.ok[:self.size].sum())
            self._rate = len(self._pos) / max(n_ok, 1)
        n_pos = int(rho * n) if len(self._pos) else 0
        pos = self._pos[torch.randint(len(self._pos), (n_pos,), device=self.dev, generator=gen)] if n_pos else None
        c = int(1.2 * (n - n_pos)) + 64
        i = self.slot(torch.randint(self.size, (c,), device=self.dev, generator=gen))
        e = torch.randint(self.N, (c,), device=self.dev, generator=gen)
        good = self.ok[i, e] & ~self.unsafe[i, e]
        i, e = i[good][:n - n_pos], e[good][:n - n_pos]
        if pos is not None:
            i, e = torch.cat([pos[:, 0], i]), torch.cat([pos[:, 1], e])
        y = self.unsafe[i, e].float()
        r = self._rate
        w = torch.where(y > 0, r / rho, (1 - r) / (1 - rho)) if n_pos else torch.ones_like(y)
        return self.pre[i, e], self.act[i, e], e, y, w

    def slot(self, i):
        """The slots of chronological indices (0: the oldest step held)."""
        return (self.head - self.size + i) % self.cap

    def sample(self, k, n, gen, newest=None):
        """n windows of k consecutive transitions within episodes (of the newest `newest` steps): states (k + 1, n, D),
        actions (k, n, A), environments (n,)."""
        lo = 0 if newest is None else max(0, self.size - newest)
        m = self.size - k + 1 - lo
        assert m > 0, "too few steps in the buffer"
        out = []
        while sum(len(e) for _, e in out) < n:
            c = int(1.25 * n) + 64
            i = lo + torch.randint(m, (c,), device=self.dev, generator=gen)
            e = torch.randint(self.N, (c,), device=self.dev, generator=gen)
            idx = self.slot(i[None] + torch.arange(k, device=self.dev)[:, None])        # (k, c)
            good = self.ok[idx, e].all(0) & self.cont[idx[:-1], e].all(0)
            out.append((idx[:, good], e[good]))
        idx = torch.cat([x for x, _ in out], 1)[:, :n]
        e = torch.cat([x for _, x in out])[:n]
        s = torch.cat([self.pre[idx[:1], e], self.post[idx, e]])
        return s, self.act[idx, e], e


def build_world_model(tasks, ecfg, device, hidden, features, init=""):
    frames = TaskFrames(tasks, mujoco.MjModel.from_xml_string(build_xml(tasks[0])), ecfg, device, 1, features)
    s = torch.zeros(1, STATE_DIM, device=device)
    s[:, S["R"]] = torch.eye(3, device=device).flatten()
    in_dim = frames.features(s, torch.zeros(1, ROBOT.act_dim, device=device),
                             torch.zeros(1, dtype=torch.long, device=device)).shape[-1]
    model = WorldModel(frames, in_dim, [int(h) for h in hidden.split(",")], prior=True).to(device)
    if init:
        ck = torch.load(init, map_location=device, weights_only=False)
        assert list(ck["tasks"]) == list(tasks) and ck.get("features") == features and bool(ck.get("prior")), \
            f"{init}: tasks {ck['tasks']}, features {ck.get('features')}, prior {ck.get('prior')}"
        model.load_state_dict(ck["model"])
    return model


class SafetyHead(torch.nn.Module):
    """The probability that an engine transition ends in a safety failure, from the world model's (normalized)
    features of its start state and action. The failures happen inside the control step (the TCP force over its limit,
    estimated from the substeps' torques; sim/gpu/base.py), so they are not a function of the model's next state:
    the termination head of SuperMimic, learned instead of analytic."""

    def __init__(self, wm, hidden=256):
        super().__init__()
        object.__setattr__(self, "wm", wm)          # (not a submodule: the world model's parameters stay its own)
        d = wm.inp.mean.shape[0]
        self.net = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.LayerNorm(hidden), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden, 1))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.constant_(self.net[-1].bias, -6.0)

    def forward(self, s, a, task):
        """Logits."""
        x = self.wm.frames.features(s, a, task)
        return self.net((x - self.wm.inp.mean) / self.wm.inp.std).squeeze(-1)


@torch.no_grad()
def renormalize(model, x, d, others=()):
    """Refit the model's input and output normalizers to features x and targets d (deltas beyond the prior),
    compensating its first and last layers (and the first layers of `others` that read its normalized features) so
    that its function stays the same."""
    m0, s0 = model.inp.mean.clone(), model.inp.std.clone()
    model.inp.fit(x)
    for first in [model.net[0]] + list(others):
        first.bias += first.weight @ ((model.inp.mean - m0) / s0)
        first.weight *= (model.inp.std / s0)[None]
    o0, so0 = model.out.mean.clone(), model.out.std.clone()
    model.out.fit(d)
    last = model.net[-1]
    last.weight *= (so0 / model.out.std)[:, None]
    last.bias.copy_((last.bias * so0 + o0 - model.out.mean) / model.out.std)


class OnlineTrainer(Trainer):
    def __init__(self, a, o):
        assert a.backend not in ("mujoco", "wm"), "the engine must be a GPU backend (mjwarp, mmp)"
        assert a.obs_noise == 0 and not a.movable_tray and not a.mix, "not supported here"
        super().__init__(a)                       # (its self.env: the engine's environments)
        self.o = o
        self.real = self.env
        self.args["online"] = vars(o)
        (self.run / "config.json").write_text(json.dumps(self.args, indent=1))
        p = self.run / "world_model.pt"
        self.wm = build_world_model(self.tasks, self.ecfg, self.dev, o.wm_hidden, o.wm_features,
                                    str(p) if p.exists() else o.wm_init)
        self.wm_opt = torch.optim.Adam(self.wm.parameters(), lr=o.wm_lr)
        self.safety = SafetyHead(self.wm).to(self.dev)
        if p.exists() and "safety" in torch.load(p, map_location="cpu", weights_only=False):
            self.safety.load_state_dict(torch.load(p, map_location=self.dev, weights_only=False)["safety"])
        self.safety_opt = torch.optim.Adam(self.safety.parameters(), lr=o.wm_lr)
        self.frames = self.wm.frames
        self.wm_task = torch.as_tensor(self.real.task_of_env, device=self.dev)   # (the model's tasks are self.tasks)
        self.buf = Replay(o.buffer, a.envs, self.dev)
        self.gen = torch.Generator(device=self.dev).manual_seed(a.seed)
        self.from_scratch = not p.exists() and not o.wm_init
        self.real_transitions = 0
        rt = self.run / "online.json"
        if rt.exists():
            self.real_transitions = json.loads(rt.read_text())["real_transitions"]
        from ..rl.vecenv import GpuVecEnv
        self.imag = GpuVecEnv("wm", self.tasks, self.real.task_of_env, self.ecfg, self._imag_provider, None,
                              device=str(self.dev), model=self.wm)
        if o.safety_head:
            self.imag.env.backend.safety_head = self.safety
        if o.algo == "bptt":
            from .bptt import DiffImagination
            self.bptt = DiffImagination(self, o)
            with torch.no_grad():       # (the policy's noise is --explore-std; checkpoints evaluate with it)
                self.model.log_std.fill_(float(np.log(o.explore_std)))
        print(f"[online] world model {sum(p.numel() for p in self.wm.parameters()) / 1e6:.1f} M parameters "
              f"({'from ' + (str(p) if p.exists() else o.wm_init) if not self.from_scratch else 'from scratch'}"
              f"{', frozen' if o.wm_frozen else ''}); buffer {o.buffer} steps x {a.envs} environments", flush=True)

    def _imag_provider(self, k, finished=None, outcomes=None, tasks=None):
        """Reset-bank entries for imagined episodes (imagined outcomes do not update the sampler)."""
        e = self.sampler.sample(k) if tasks is None else self.sampler.sample_within(tasks, self.bank_T)
        return e, self.bank_S[e], self.bank_T[e]

    # ------------------------------------------------------------- the engine
    def _mstate(self, env):
        b = env.backend
        x = torch.cat([b.qpos, b.qvel, env.grip_cmd[:, None]], 1)
        return x, self.frames.from_mujoco(torch.nan_to_num(x), self.wm_task)

    @torch.no_grad()
    def step_real(self, n):
        """n control steps of the engine's environments under the current policy (sampled actions), into the buffer."""
        st = dict(done=0, success=0, safety=0, task_n=np.zeros(len(self.tasks)), task_s=np.zeros(len(self.tasks)),
                  fam_n=np.zeros(len(FAMILIES)), fam_s=np.zeros(len(FAMILIES)))
        env = self.real
        for _ in range(n):
            ob = self._obs(env.observe())
            if self.o.algo == "bptt":           # (PPO updates the observation normalizer in collect)
                self.model.norm.update(ob["prop"])
                mu = self.model.actor(self._points(ob), self.model.norm(ob["prop"]))
                act = mu + self.o.explore_std * torch.randn_like(mu)
            else:
                act = self.model.dist(self._points(ob), ob["prop"]).sample()
            x0, pre = self._mstate(env.env)
            out = env.simulate(act)
            x1, post = self._mstate(env.env)
            done = out[2]
            r, done, info, _, finished = env.finish(*out)
            self.buf.add(pre, act, post, torch.as_tensor(done, device=self.dev), sane(x0) & sane(x1),
                         torch.as_tensor(info["safety"], device=self.dev))
            ids = np.nonzero(done)[0]
            if len(ids):
                succ = info["success"][ids]
                st["done"] += len(ids); st["success"] += int(succ.sum()); st["safety"] += int(info["safety"][ids].sum())
                np.add.at(st["task_n"], self.bank_T[finished], 1); np.add.at(st["task_s"], self.bank_T[finished], succ)
                np.add.at(st["fam_n"], self.bank_F[finished], 1); np.add.at(st["fam_s"], self.bank_F[finished], succ)
        self.real_transitions += n * env.N
        return st

    # ------------------------------------------------------------- the world model
    def _wm_loss(self, s, act, tk):
        pred, loss = s[0], 0.0
        for j in range(act.shape[0]):
            pred = self.wm(pred, act[j], tk)
            err = self.frames.delta(s[j + 1], pred) / self.wm.out.std
            loss = loss + torch.nn.functional.huber_loss(err, torch.zeros_like(err), delta=1.0)
        return loss / act.shape[0], pred

    def fit_wm(self, n):
        o = self.o
        total, sl, p_pos, p_neg = 0.0, 0.0, 0.0, 0.0
        for _ in range(n):
            s, act, e = self.buf.sample(o.wm_k, o.wm_batch, self.gen)
            loss, _ = self._wm_loss(s, act, self.wm_task[e])
            self.wm_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
            self.wm_opt.step()
            total += loss.item()
            # the safety head (on the world model's features; their normalizer is the world model's)
            s0, a0, e0, y, w = self.buf.transitions(o.wm_batch, self.gen)
            logit = self.safety(s0, a0, self.wm_task[e0])
            l = (torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).mean()
            self.safety_opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.safety.parameters(), 1.0)
            self.safety_opt.step()
            with torch.no_grad():
                p = torch.sigmoid(logit)
                sl += l.item()
                p_pos += float(p[y > 0].mean()) if (y > 0).any() else float("nan")
                p_neg += float(p[y == 0].mean())
        n = max(n, 1)
        return dict(wm_loss=total / n, safety_loss=sl / n, safety_p_unsafe=p_pos / n, safety_p_safe=p_neg / n,
                    unsafe_rate=getattr(self.buf, "_rate", float("nan")))

    @torch.no_grad()
    def fresh_error(self, newest):
        """The model's one-step error on the newest transitions, before it is fitted to them: loss, median part error
        [mm] (all, and where the part moved over 0.5 mm) and the copy-the-start-state error."""
        s, act, e = self.buf.sample(1, 16384, self.gen, newest=newest)
        loss, pred = self._wm_loss(s, act, self.wm_task[e])
        err = (pred[:, S["p"]] - s[1][:, S["p"]]).norm(dim=-1) * 1e3
        copy = (s[0][:, S["p"]] - s[1][:, S["p"]]).norm(dim=-1) * 1e3
        mv = copy > 0.5
        med = lambda x: float(x.median()) if len(x) else float("nan")
        return dict(wm_fresh_loss=loss.item(), wm_fresh_mm=med(err), wm_fresh_moving_mm=med(err[mv]),
                    copy_moving_mm=med(copy[mv]), moving=float(mv.float().mean()))

    @torch.no_grad()
    def renormalize(self):
        s, act, e = self.buf.sample(1, 200000, self.gen)
        tk = self.wm_task[e]
        renormalize(self.wm, self.frames.features(s[0], act[0], tk), self.frames.delta(s[0], s[1]) - self.wm.prior(s[0]),
                    others=[self.safety.net[0]])

    # ------------------------------------------------------------- imagination
    @torch.no_grad()
    def sync(self):
        """The imagined environments := the engine's (same tasks, environment by environment)."""
        a, b = self.real.env, self.imag.env
        b.backend.write(torch.arange(a.N, device=self.dev), a.backend.qpos, a.backend.qvel)
        b.t[:] = a.t
        for k in ("hold", "lift_phi", "goal", "prev_action", "last_force", "tray", "grip_cmd", "hist"):
            getattr(b, k).copy_(getattr(a, k))
        for name in ("turns", "bayonet"):
            src, dst = getattr(a, name), getattr(b, name)
            for k, v in vars(src).items():
                if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == a.N:
                    getattr(dst, k).copy_(v)
        for k in ("entry", "next_entry", "next_state", "next_task"):
            getattr(self.imag, k)[:] = getattr(self.real, k)

    def save(self, keep=False):
        torch.save(dict(model=self.wm.state_dict(), safety=self.safety.state_dict(), tasks=self.tasks, hidden=self.o.wm_hidden, data=None,
                        engines=[self.a.backend], features=self.o.wm_features, prior=1,
                        policy=str(self.run / "checkpoint.pt"), arch="mlp", gnn=None, robot=NA, it=self.it),
                   self.run / "world_model.pt.tmp")
        os.replace(self.run / "world_model.pt.tmp", self.run / "world_model.pt")
        (self.run / "online.json").write_text(json.dumps(dict(real_transitions=self.real_transitions, it=self.it)))
        super().save(keep)
        if keep:
            import shutil
            shutil.copy(self.run / "world_model.pt", self.run / f"world_model_{self.it:06d}.pt")

    def train(self):
        a, o = self.a, self.o
        log_f = open(self.run / "log.jsonl", "a")
        t_start = time.time()
        start_it = self.it
        while self.it < a.iters:
            t0 = time.time()
            rs = self.step_real(o.real_steps)
            t1 = time.time()
            rec = self.fresh_error(o.real_steps) if self.buf.size >= o.wm_k + o.real_steps else {}
            # (a resumed run: a few iterations to refill the buffer, which checkpoints do not keep)
            warm = self.it < o.warmup if start_it == 0 else self.it - start_it < 8
            if not o.wm_frozen:
                if self.from_scratch and (self.it == 5 or self.it == o.warmup - 1 or
                                          (self.it % o.renorm_every == 0 and 0 < self.it <= o.renorm_until)):
                    self.renormalize()
                if self.buf.size > o.wm_k:
                    rec.update(self.fit_wm(o.wm_warmup_steps if warm else o.wm_steps))
            t2 = time.time()
            losses, st = {}, None
            if not warm and o.algo == "bptt":
                t3 = time.time()
                losses = self.bptt.update()
            elif not warm:
                self.sync()
                self.env = self.imag
                try:
                    batch, st = self.collect()
                finally:
                    self.env = self.real
                t3 = time.time()
                losses = self.update(batch)
            else:
                t3 = time.time()
            self.it += 1
            n_ep = max(rs["done"], 1)
            rec.update(it=self.it, real_transitions=self.real_transitions, imagined_transitions=self.transitions,
                       warmup=warm, t_real=t1 - t0, t_wm=t2 - t1, t_imagine=t3 - t2, t_update=time.time() - t3,
                       lr=self.lr, std=float(self.model.std().mean().detach()),
                       episodes=rs["done"], success=rs["success"] / n_ep, safety=rs["safety"] / n_ep,
                       task_n=rs["task_n"].tolist(), task_s=rs["task_s"].tolist(),
                       fam_n=rs["fam_n"].tolist(), fam_s=rs["fam_s"].tolist(), **losses)
            if st is not None:
                rec.update(imag_episodes=st["done"], imag_success=st["success"] / max(st["done"], 1),
                           imag_safety=st["safety"] / max(st["done"], 1))
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            if self.it % 10 == 0 or self.it <= 3:
                print(f"it {self.it} real={self.real_transitions / 1e6:.1f}M imag={self.transitions / 1e6:.1f}M "
                      f"real_success={rec['success']:.3f} ({rs['done']} ep) safety={rec['safety']:.3f} "
                      f"imag_success={rec.get('imag_success', float('nan')):.3f} wm_loss={rec.get('wm_loss', float('nan')):.4f} "
                      f"fresh_mm={rec.get('wm_fresh_moving_mm', float('nan')):.2f} (copy {rec.get('copy_moving_mm', float('nan')):.2f}) "
                      f"kl={losses.get('kl', float('nan')):.4f} J={losses.get('J', float('nan')):.3f} p_succ={losses.get('p_succ', float('nan')):.4f} vloss={losses.get('critic_loss', float('nan')):.4f} std={rec['std']:.3f} times real {t1 - t0:.1f} wm {t2 - t1:.1f} "
                      f"imag {t3 - t2:.1f} update {rec['t_update']:.1f}s", flush=True)
            if self.it % a.save_every == 0 or self.it == a.iters:
                self.save(keep=self.it % a.keep_every == 0 or self.it == a.iters)
            if (time.time() - t_start) / 3600 > a.max_hours:
                self.save()
                break


def main():
    o, rest = online_args()
    tr = OnlineTrainer(parse(rest), o)
    tr.train()
    for p in tr._children:
        p.wait()


if __name__ == "__main__":
    main()
