"""Teacher-student distillation by DAgger: a recurrent student (rl/nets.py StudentActor) learns a trained teacher's
actions while observing only what the real cell can give (--obs-noise-profile, e.g. "real_held": a part not held is
seen, a held one only by the grasp lock), the teacher what it was trained on (--teacher-profile, e.g. "real": a hidden
part's simulation pose with noise). After SGS (sgs-rl.github.io: a point-cloud teacher distilled by DAgger into an RGB
student); here the student is state-based, a first step towards an image student.

Per iteration: --steps control steps of all environments. Each episode is driven by the teacher with probability beta
(falling from --beta-start to 0 over --beta-anneal iterations), else by the student: its action mean, sampled with the
teacher's std (as evaluations sample). Every visited state is labelled with the teacher's action mean; the student
regresses them (MSE) by backpropagation through time over the iteration's steps, from the hidden states it carried
in. The student starts as the teacher (its recurrent and extra paths at zero), so iteration 0 is the teacher acting on
the student's observations.

Environments, reset banks and sampler, simulators, checkpoints and background evaluations as train.py (its options
apply; the PPO ones are unused). Checkpoints hold the student (evaluate.py runs them).

python -m assembly_policy.distill --robot piper --layout piper_real --teacher runs/<run>/model_000600.pt \\
    --teacher-profile real --obs-noise 1 --obs-noise-profile real_held --run-dir runs/<student> --backend mmp ...
"""
from __future__ import annotations

import os
import sys

if "--robot" in sys.argv[:-1]:      # the simulation modules' robot and layout, set before they load
    os.environ["ASSEMBLENIST_ROBOT"] = sys.argv[sys.argv.index("--robot") + 1]
if "--layout" in sys.argv[:-1]:
    os.environ["ASSEMBLENIST_LAYOUT"] = sys.argv[sys.argv.index("--layout") + 1]

import argparse
import json
import time

import numpy as np
import torch

from .evaluate import student_extra
from .rl.nets import ActorCritic, StudentActor
from .rl.obs_noise import ObsNoise
from .sim.env import HISTORY, PROPRIO_DIM
from .sim.resets import FAMILIES
from .sim.robot_spec import ROBOT
from .sim.tasks import resolve_tasks
from .train import Trainer, parse


def parse_distill(argv=None):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--teacher", required=True, help="the teacher's checkpoint (train.py)")
    ap.add_argument("--teacher-profile", default="real", help="the teacher's perception profile (rl/obs_noise.py)")
    ap.add_argument("--beta-start", type=float, default=0.5, help="the share of teacher-driven episodes at the start")
    ap.add_argument("--beta-anneal", type=int, default=100, help="iterations over which that share falls to 0")
    ap.add_argument("--gru", type=int, default=256)
    ap.add_argument("--student-lr", type=float, default=3e-4)
    ap.add_argument("--student-epochs", type=int, default=2)
    ap.add_argument("--student-minibatches", type=int, default=4, help="per epoch, split over the environments")
    ap.add_argument("--grip-weight", type=float, default=1.0, help="the gripper action's weight in the loss")
    ap.add_argument("--arm-clip", type=float, default=3.0,
                    help="the loss compares arm action means clipped to +-this (larger leads are force-clamped anyway)")
    ap.add_argument("--grip-clip", type=float, default=1.0, help="... the gripper's to +-this (its latch acts at +-0.5)")
    d, rest = ap.parse_known_args(argv)
    a = parse(rest)
    for k, v in vars(d).items():
        setattr(a, k, v)
    return a


class Distiller(Trainer):
    def __init__(self, a):
        self._defer_resume = True
        super().__init__(a)
        if self.noise is None or not self.noise.real:
            raise SystemExit("distill: the student needs a real perception profile (--obs-noise 1 --obs-noise-profile ...)")
        td = torch.load(a.teacher, map_location=self.dev, weights_only=False)
        ta = td["args"]
        if resolve_tasks(ta.get("tasks", "all20")) != self.tasks:
            raise SystemExit(f"distill: the teacher's tasks {ta.get('tasks')} differ from --tasks {a.tasks} (point tables)")
        for k in ("n_part", "n_fix", "n_grip"):
            if ta[k] != getattr(a, k):
                raise SystemExit(f"distill: the teacher's {k} {ta[k]} differs from {getattr(a, k)}")
        n_pts, pdim = self.pts.n_pts, HISTORY * PROPRIO_DIM
        self.teacher = ActorCritic(n_pts, proprio_dim=pdim, act_dim=ROBOT.act_dim, max_std=ta.get("max_std", 2.0),
                                   min_std=ta.get("min_std", 1e-3)).to(self.dev)
        self.teacher.load_state_dict(td["model"]); self.teacher.eval()
        self.tnoise = ObsNoise(a.envs, a.obs_noise, self.dev, a.seed + 101, a.teacher_profile)
        self.model = StudentActor.from_teacher(self.teacher, n_pts, pdim, ROBOT.act_dim, extra_dim=1, gru=a.gru).to(self.dev)
        self.opt = torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad], lr=a.student_lr)
        self.lr = a.student_lr
        self.args["student"] = dict(extra_dim=1, gru=a.gru, teacher=str(a.teacher), teacher_profile=a.teacher_profile)
        (self.run / "config.json").write_text(json.dumps(self.args, indent=1))
        self._defer_resume = False
        self._maybe_resume()
        self.h = self.model.init_h(a.envs, self.dev)
        self.by_teacher = torch.zeros(a.envs, dtype=torch.bool, device=self.dev)
        self._draw_drivers(torch.arange(a.envs, device=self.dev))

    def _maybe_resume(self):
        if getattr(self, "_defer_resume", False):
            return
        p = self.run / "checkpoint.pt"
        if p.exists():
            d = torch.load(p, map_location=self.dev, weights_only=False)
            self.model.load_state_dict(d["model"]); self.opt.load_state_dict(d["opt"])
            self.it, self.transitions = d["it"], d["transitions"]
            sp = self.run / "sampler.pt"
            if sp.exists():
                st = torch.load(sp, weights_only=False)
                if len(st["cnt"]) == self.sampler.M:
                    self.sampler.load_state_dict(st)
            print(f"[distill] resumed at iteration {self.it}", flush=True)

    def beta(self):
        a = self.a
        return a.beta_start * max(0.0, 1.0 - self.it / a.beta_anneal) if a.beta_anneal > 0 else 0.0

    def _draw_drivers(self, ids):
        self.by_teacher[ids] = torch.rand(len(ids), device=self.dev) < self.beta()

    # ------------------------------------------------------------- rollout
    def collect(self):
        a, N, T = self.a, self.a.envs, self.a.steps
        keys = self.obs_keys
        buf = {k: [] for k in keys}
        extras, labels, dones, valids = [], [], [], []
        h0 = self.h.detach().clone()
        st = dict(done=0, success=0, safety=0, s_done=0, s_success=0, s_safety=0, sim=0.0, ep_len=[],
                  fam_n=np.zeros(len(FAMILIES)), fam_s=np.zeros(len(FAMILIES)), err=0.0)
        self.model.eval()
        for t in range(T):
            o = self.env.observe()
            ob = self._obs(o)                                         # (the student's perception: self.noise)
            f = lambda k, dt=torch.float32: torch.as_tensor(o[k], dtype=dt, device=self.dev)
            tob = self.tnoise(dict(prop=f("proprio"), task=f("task", torch.long), tcp_p=f("tcp_p"), tcp_R=f("tcp_R"),
                                   part_p=f("part_p"), part_q=f("part_q"), finger=f("finger")))
            extra = student_extra(self.noise, N, self.dev)
            with torch.no_grad():
                tmean = self.teacher.dist(torch.nan_to_num(self._points(tob)), torch.nan_to_num(tob["prop"])).mean
                smean, self.h = self.model.step(torch.nan_to_num(self._points(ob)), torch.nan_to_num(ob["prop"]), extra, self.h)
                mean = torch.where(self.by_teacher[:, None], tmean, smean)
                act = mean + self.model.std() * torch.randn_like(mean)
                st["err"] += float(((self._clip(smean) - self._clip(tmean)) ** 2).mean())
            t1 = time.perf_counter()
            r, done, info, final_obs, finished = self.env.step(act.cpu().numpy())
            st["sim"] += time.perf_counter() - t1
            for k in keys:
                buf[k].append(ob[k])
            extras.append(extra); labels.append(tmean)
            dones.append(torch.as_tensor(done, device=self.dev)); valids.append(torch.as_tensor(info["valid"], device=self.dev))
            ids = np.nonzero(done)[0]
            if len(ids):
                self.noise.reset(ids); self.tnoise.reset(ids)
                tid = torch.as_tensor(ids, device=self.dev)
                stu = ~self.by_teacher[tid].cpu().numpy()
                self.h[tid] = 0.0
                succ, safe = info["success"][ids], info["safety"][ids]
                st["done"] += len(ids); st["success"] += int(succ.sum()); st["safety"] += int(safe.sum())
                st["s_done"] += int(stu.sum()); st["s_success"] += int(succ[stu].sum()); st["s_safety"] += int(safe[stu].sum())
                st["ep_len"] += info["ep_len"][ids].tolist()
                np.add.at(st["fam_n"], self.bank_F[finished][stu], 1); np.add.at(st["fam_s"], self.bank_F[finished][stu], succ[stu])
                self._draw_drivers(tid)
        batch = {k: torch.stack(v) for k, v in buf.items()}
        batch.update(extra=torch.stack(extras), label=torch.stack(labels), done=torch.stack(dones),
                     valid=torch.stack(valids), h0=h0)
        self.transitions += int(batch["valid"].sum())
        st["err"] /= T
        return batch, st

    def _clip(self, act):
        """Actions as the loss compares them: the arm's within +-arm_clip, the gripper's within +-grip_clip."""
        n = ROBOT.n_arm
        return torch.cat([act[..., :n].clamp(-self.a.arm_clip, self.a.arm_clip),
                          act[..., n:].clamp(-self.a.grip_clip, self.a.grip_clip)], -1)

    # ------------------------------------------------------------- the student's update (BPTT over the steps)
    def update(self, batch):
        a = self.a
        self.model.train()
        T, N = batch["done"].shape
        w = torch.ones(ROBOT.act_dim, device=self.dev)
        w[ROBOT.n_arm:] = a.grip_weight
        mb = N // a.student_minibatches
        loss_sum, n = 0.0, 0
        for _ in range(a.student_epochs):
            perm = torch.randperm(N, device=self.dev)
            for i in range(a.student_minibatches):
                cols = perm[i * mb:(i + 1) * mb]
                h = batch["h0"][cols]
                self.opt.zero_grad(set_to_none=True)
                loss = torch.zeros((), device=self.dev)
                cnt = torch.zeros((), device=self.dev)
                for t in range(T):
                    ob = {k: batch[k][t, cols] for k in self.obs_keys}
                    mean, h = self.model.step(torch.nan_to_num(self._points(ob)), torch.nan_to_num(ob["prop"]),
                                              batch["extra"][t, cols], h)
                    v = batch["valid"][t, cols].float()
                    loss = loss + ((((self._clip(mean) - self._clip(batch["label"][t, cols])) ** 2) * w).sum(-1) * v).sum()
                    cnt = cnt + v.sum()
                    h = torch.where(batch["done"][t, cols][:, None], torch.zeros_like(h), h)
                loss = loss / cnt.clamp_min(1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), a.max_grad)
                self.opt.step()
                loss_sum += loss.item(); n += 1
        return dict(loss=loss_sum / max(n, 1))

    def train(self):
        a = self.a
        log_f = open(self.run / "log.jsonl", "a")
        t_start = time.time()
        while self.it < a.iters:
            t0 = time.time()
            batch, st = self.collect()
            t1 = time.time()
            losses = self.update(batch)
            del batch
            self.it += 1
            sd = max(st["s_done"], 1)
            rec = dict(it=self.it, transitions=self.transitions, beta=self.beta(), fps=a.envs * a.steps / (time.time() - t0),
                       t_sim=st["sim"], t_update=time.time() - t1, episodes=st["done"], success=st["success"] / max(st["done"], 1),
                       student_episodes=st["s_done"], student_success=st["s_success"] / sd, student_safety=st["s_safety"] / sd,
                       rollout_mse=st["err"],
                       fam_success={f: (st["fam_s"][i] / st["fam_n"][i] if st["fam_n"][i] else None) for i, f in enumerate(FAMILIES)},
                       **losses)
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            if self.it % 10 == 0 or self.it <= 3:
                fam = " ".join(f"{f[:4]}={v:.2f}" for f, v in rec["fam_success"].items() if v is not None)
                print(f"it {self.it} T={self.transitions / 1e6:.1f}M fps={rec['fps']:.0f} beta={rec['beta']:.2f} "
                      f"student_success={rec['student_success']:.3f} (n={st['s_done']}) [{fam}] safety={rec['student_safety']:.3f} "
                      f"all={rec['success']:.3f} loss={losses['loss']:.4f} rollout_mse={st['err']:.4f} "
                      f"sim={st['sim']:.1f}s update={rec['t_update']:.1f}s", flush=True)
            if self.it % a.save_every == 0 or self.it == a.iters:
                self.save(keep=self.it % a.keep_every == 0 or self.it == a.iters)
            if (time.time() - t_start) / 3600 > a.max_hours:
                self.save()
                break


def main():
    d = Distiller(parse_distill())
    d.train()
    for p in d._children:
        p.wait()


if __name__ == "__main__":
    main()
