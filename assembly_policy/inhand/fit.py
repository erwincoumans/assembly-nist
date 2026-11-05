"""Fit the in-hand pose estimator (model.py) to logged rollouts (collect.py), and report its error against the prior
(a camera-less tracker: the part where last seen, held by the locked grasp) on the held-out environments.

python -m assembly_policy.inhand.fit --robot piper --layout piper_real --data <data>/inhand/rollouts_s*.npz \
    --out <data>/inhand/estimator.pt
"""
from __future__ import annotations

import os
import sys

if "--robot" in sys.argv[:-1]:      # the simulation modules' robot and layout, set before they load
    os.environ["ASSEMBLENIST_ROBOT"] = sys.argv[sys.argv.index("--robot") + 1]
if "--layout" in sys.argv[:-1]:
    os.environ["ASSEMBLENIST_LAYOUT"] = sys.argv[sys.argv.index("--layout") + 1]

import argparse
import glob
import json
import time

import numpy as np
import torch

from ..rl.obs import quat_to_mat_torch
from ..sim.scene import TORQUE_LIMIT
from ..sim.tasks import TASKS, goal_pose
from .model import POINTS, InHandEstimator, relative, rot6


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


@torch.no_grad()
def build(path, all_tasks, dev):
    """One rollout file -> per step (T, N): features, the prior and the truth in the TCP's frame, the loss mask
    (the part hidden) and the hidden state's restarts, and per environment: held out."""
    d = np.load(path)
    t_ = lambda k: torch.as_tensor(d[k], device=dev)
    part, tcp, err = t_("part"), t_("tcp"), t_("err")
    held, seen, done = t_("held"), t_("seen"), t_("done")
    T, N = held.shape
    task = torch.as_tensor([all_tasks.index(n) for n in d["tasks"]], device=dev)[t_("task")]
    goals = torch.as_tensor(np.stack([goal_pose(TASKS[n])[0] for n in all_tasks]), dtype=torch.float32, device=dev)
    tcp_R = quat_to_mat_torch(tcp[..., 3:])
    arm = err[..., 11:14]
    sp = part[..., :3] + err[..., :3] - arm                      # sightings in the camera's world (the arm's error out)
    sq = quat_mul(part[..., 3:], err[..., 3:7])
    new = torch.zeros(T, N, dtype=torch.bool, device=dev)
    new[0], new[1:] = True, done[:-1]
    look = seen | new
    prior_p, prior_R = torch.empty(T, N, 3, device=dev), torch.empty(T, N, 3, 3, device=dev)
    lp, lR = sp[0].clone(), quat_to_mat_torch(sq[0])
    gp, gR = torch.zeros(N, 3, device=dev), torch.eye(3, device=dev).repeat(N, 1, 1)
    was = torch.zeros(N, dtype=torch.bool, device=dev)
    age = torch.zeros(T, N, device=dev)
    a = torch.zeros(N, device=dev)
    for t in range(T):                                           # (rl/obs_noise.py, profile real_lock)
        lp = torch.where(look[t][:, None], sp[t], lp)
        lR = torch.where(look[t][:, None, None], quat_to_mat_torch(sq[t]), lR)
        a = torch.where(look[t], torch.zeros_like(a), a + 1)
        age[t] = a
        start = held[t] & (~was | new[t])
        Rt = tcp_R[t].transpose(1, 2)
        gp = torch.where(start[:, None], (Rt @ (lp + arm[t] - tcp[t, :, :3])[:, :, None])[:, :, 0], gp)
        gR = torch.where(start[:, None, None], Rt @ lR, gR)
        hp = tcp[t, :, :3] + (tcp_R[t] @ gp[:, :, None])[:, :, 0]
        hR = tcp_R[t] @ gR
        prior_p[t] = torch.where(held[t][:, None], hp, lp + arm[t])
        prior_R[t] = torch.where(held[t][:, None, None], hR, lR)
        lp = torch.where(held[t][:, None], hp - arm[t], lp)
        lR = torch.where(held[t][:, None, None], hR, lR)
        was = held[t]
    pr_p, pr_R = relative(tcp[..., :3], tcp_R, prior_p, prior_R)
    tr_p, tr_R = relative(tcp[..., :3], tcp_R, part[..., :3], part[..., 3:])
    goal = goals[task][None].expand(T, N, 3) + err[..., 7:10] + arm
    g_p = (tcp_R.transpose(-1, -2) @ (goal - tcp[..., :3])[..., None])[..., 0]
    onehot = torch.nn.functional.one_hot(task, len(all_tasks)).float()[None].expand(T, N, -1)
    # tau, lead and grip are logged after step t's action: the estimate at t (before acting) has the previous step's
    # (zero at an episode's start), as a real arm gives them
    prev = lambda v: torch.where(new.reshape(T, N, *([1] * (v.dim() - 2))), torch.zeros_like(v),
                                 torch.cat([torch.zeros_like(v[:1]), v[:-1]]))
    x = torch.cat([pr_p, rot6(pr_R), g_p, t_("prop"),
                   prev(t_("tau")) / torch.as_tensor(TORQUE_LIMIT, device=dev, dtype=torch.float32),
                   prev(t_("lead")), prev(t_("grip")[..., None]), held[..., None].float(), (age / 100).clamp(max=3)[..., None],
                   onehot], -1)
    return dict(x=x, prior_p=pr_p, prior_R=pr_R, true_p=tr_p, true_R=tr_R, mask=~look, reset=look, held=held, age=age,
                test=t_("test"))


def point_error(p, R, tp, tR):
    """(...,) mean distance [m] of POINTS under two poses."""
    P = torch.as_tensor(POINTS, device=p.device, dtype=p.dtype)
    return ((p[..., None, :] + (R @ P.T).transpose(-1, -2)) - (tp[..., None, :] + (tR @ P.T).transpose(-1, -2))).norm(dim=-1).mean(-1)


def report(model, data, L, dev, label):
    """The held-out environments' error, prior vs estimate, over their whole rollouts."""
    rows = {}
    for d in data:
        cols = torch.nonzero(d["test"])[:, 0]
        with torch.no_grad():
            out, _ = model(d["x"][:, cols], d["reset"][:, cols])
        ep, eR = model.apply(out, d["prior_p"][:, cols], d["prior_R"][:, cols])
        e_est = point_error(ep, eR, d["true_p"][:, cols], d["true_R"][:, cols]) * 1000
        e_pri = point_error(d["prior_p"][:, cols], d["prior_R"][:, cols], d["true_p"][:, cols], d["true_R"][:, cols]) * 1000
        m, h, age = d["mask"][:, cols], d["held"][:, cols], d["age"][:, cols]
        for name, sel in (("hidden", m), ("held", m & h), ("hidden, not held", m & ~h), ("held, < 1 s", m & h & (age < 25)),
                          ("held, > 4 s", m & h & (age > 100))):
            r = rows.setdefault(name, [[], []])
            r[0].append(e_pri[sel]); r[1].append(e_est[sel])
    print(f"{label}: point error [mm] mean / median / 90%, prior -> estimate", flush=True)
    res = {}
    for name, (a, b) in rows.items():
        a, b = torch.cat(a), torch.cat(b)
        if len(a) == 0:
            continue
        q = lambda v: (v.mean().item(), v.median().item(), v.quantile(0.9).item() if len(v) < 2 ** 24 else v[:2 ** 24].quantile(0.9).item())
        pa, pb = q(a), q(b)
        res[name] = dict(n=len(a), prior=pa, estimate=pb)
        print(f"  {name:18s} n={len(a):9d}  {pa[0]:6.2f} / {pa[1]:6.2f} / {pa[2]:6.2f}  ->  {pb[0]:6.2f} / {pb[1]:6.2f} / {pb[2]:6.2f}",
              flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=None, help="(read before the simulation modules load)")
    ap.add_argument("--layout", default=None, help="(read before the simulation modules load)")
    ap.add_argument("--data", nargs="+", required=True, help="collect.py outputs (globs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256, help="windows per step")
    ap.add_argument("--window", type=int, default=160)
    ap.add_argument("--burn-in", type=int, default=32, help="steps of each window without loss")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--report-every", type=int, default=2000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    files = sorted(f for g in a.data for f in glob.glob(g))
    all_tasks = sorted({str(n) for f in files for n in np.load(f)["tasks"]})
    data = [build(f, all_tasks, dev) for f in files]
    print(f"{len(files)} files, {sum(d['x'].shape[0] * d['x'].shape[1] for d in data)} steps, tasks {all_tasks}", flush=True)
    model = InHandEstimator(data[0]["x"].shape[-1], a.hidden).to(dev)
    xs = torch.cat([d["x"][:, ~d["test"]].reshape(-1, d["x"].shape[-1]) for d in data])
    model.mean.copy_(xs.mean(0)); model.std.copy_(xs.std(0).clamp_min(1e-3))
    del xs
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    train_cols = [torch.nonzero(~d["test"])[:, 0] for d in data]
    L, B = a.window, a.batch
    t0 = time.time()
    report(model, data, L, dev, "prior")
    for step in range(1, a.steps + 1):
        k = int(torch.randint(len(data), (1,)))
        d, cols = data[k], train_cols[k]
        T = d["x"].shape[0]
        c = cols[torch.randint(len(cols), (B,), device=dev)]
        s = torch.randint(0, T - L + 1, (B,), device=dev)
        ti = s[None] + torch.arange(L, device=dev)[:, None]                    # (L, B)
        g = lambda v: v[ti, c[None]]
        reset = g(d["reset"]).clone(); reset[0] = True
        out, _ = model(g(d["x"]), reset)
        ep, eR = model.apply(out, g(d["prior_p"]), g(d["prior_R"]))
        e = point_error(ep, eR, g(d["true_p"]), g(d["true_R"]))
        m = g(d["mask"]).clone(); m[:a.burn_in] = False
        loss = (e * m).sum() / m.sum().clamp_min(1) * 1000                     # (mm)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            print(f"step {step}: loss {loss.item():.3f} mm, {time.time() - t0:.0f}s", flush=True)
        if step % a.report_every == 0 or step == a.steps:
            res = report(model, data, L, dev, f"step {step}")
            torch.save(dict(model=model.state_dict(), in_dim=data[0]["x"].shape[-1], hidden=a.hidden, tasks=all_tasks,
                            args=vars(a), files=files, report=res), a.out)
    print(f"saved {a.out}", flush=True)


if __name__ == "__main__":
    main()
