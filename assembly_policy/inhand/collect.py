"""Logged rollouts of a policy for fitting an in-hand pose estimator: the policy acts as it was trained (its perception
profile, rl/obs_noise.py "real"), with extra action noise on a share of the environments, from reset-bank starts; one
environment in `test_every` starts from the evaluation banks and is held out.

python -m assembly_policy.inhand.collect --robot piper --layout piper_real --policy runs/<run>/model_001000.pt \
    --bank-dir <banks> --backend-kw '<as trained>' --out <data>/inhand/rollouts_s0.npz --envs 4096 --steps 1500

Saved, per step (T, N): prop (the newest proprio frame: TCP pose, twist, joints, fingers, previous action), tau (the
arm's joint torques over the step), lead (its joint targets' lead, after the force clamp), grip (the gripper command),
part and tcp (true poses: p, wxyz), held (the perception's grasp), seen (the camera sees the part: not held, beyond
OCCLUDE), err (the episode's perception errors: the sighting's bias dp 3 and dq 4, the fixture's offset 4, the arm's
error 3), done (the step ended an episode; the next row is a new one); per environment: task, test, noisy.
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
from pathlib import Path

import numpy as np
import torch

from ..evaluate import TorchPolicy, env_config
from ..rl.obs_noise import OCCLUDE
from ..sim.env import PROPRIO_DIM
from ..sim.gpu import make_env
from ..sim.layout import LAYOUT
from ..sim.robot import ARM_DOF
from ..sim.tasks import BANK_DIR, resolve_tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=None, help="(read before the simulation modules load)")
    ap.add_argument("--layout", default=LAYOUT, help="(read before the simulation modules load)")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bank-dir", default=BANK_DIR)
    ap.add_argument("--backend", default="mmp")
    ap.add_argument("--backend-kw", default="{}")
    ap.add_argument("--tasks", default=None, help="default: the policy's")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--obs-noise", type=float, default=1.0, help="the perception errors' scale (profile real)")
    ap.add_argument("--force-clamp", type=float, default=None, help="default: the policy's")
    ap.add_argument("--force-limit", type=float, default=None, help="default: the policy's")
    ap.add_argument("--noise-share", type=float, default=0.25, help="environments with extra action noise")
    ap.add_argument("--noise", type=float, default=0.3, help="std of the extra action noise")
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    probe = TorchPolicy(a.policy, ["R4"], "cpu")
    tasks = resolve_tasks(a.tasks or probe.args.get("tasks", "all20"))
    pol = TorchPolicy(a.policy, tasks, a.device, obs_noise=a.obs_noise, seed=a.seed, noise_profile="real")
    cfg = env_config(pol.args)
    if a.force_clamp is not None:
        cfg.force_clamp = a.force_clamp
    if a.force_limit is not None:
        cfg.force_limit = a.force_limit
    N, T = a.envs, a.steps
    task = np.arange(N) % len(tasks)
    test = (np.arange(N) // len(tasks)) % a.test_every == 0
    noisy = rng.random(N) < a.noise_share
    banks = {(k, split): np.load(Path(a.bank_dir) / f"{t}_{split}.npz")["states"]
             for k, t in enumerate(tasks) for split in ("train", "eval")}

    def starts(ids):
        return np.stack([banks[(int(task[i]), "eval" if test[i] else "train")][
            rng.integers(len(banks[(int(task[i]), "eval" if test[i] else "train")]))] for i in ids])

    env = make_env(a.backend, tasks, task, cfg, device=a.device, **json.loads(a.backend_kw))
    env.set_states(np.arange(N), starts(np.arange(N)), task)
    z = lambda *shape: np.zeros((T, N) + shape, np.float32)
    rec = dict(prop=z(PROPRIO_DIM), tau=z(ARM_DOF), lead=z(ARM_DOF), grip=z(), part=z(7), tcp=z(7), err=z(14),
               held=np.zeros((T, N), bool), seen=np.zeros((T, N), bool), done=np.zeros((T, N), bool))
    act_noise = np.where(noisy, a.noise, 0.0)[:, None].astype(np.float32)
    t0 = time.time()
    from ..sim.gpu.base import mat_to_quat
    for t in range(T):
        o = env.observe_torch()
        act = pol(env)                                      # (the perception's step: sightings, grasps)
        act = act + act_noise * rng.standard_normal(act.shape).astype(np.float32)
        nz = pol.noise
        tcp_q = mat_to_quat(o["tcp_R"])
        rec["prop"][t] = env.hist[:, -1].cpu().numpy()
        rec["part"][t] = torch.cat([o["part_p"], o["part_q"]], 1).cpu().numpy()
        rec["tcp"][t] = torch.cat([o["tcp_p"], tcp_q], 1).cpu().numpy()
        held = nz.held
        rec["held"][t] = held.cpu().numpy()
        rec["seen"][t] = (~held & ((o["part_p"] - o["tcp_p"]).norm(dim=1) > OCCLUDE)).cpu().numpy()
        rec["err"][t] = torch.cat([nz.part_dp, nz.part_dq, nz.fix_off, nz.arm + nz.drift], 1).cpu().numpy()
        _, done, info = env.step(act)
        rec["tau"][t] = torch.nan_to_num(env.last_tau).cpu().numpy()
        rec["lead"][t] = env.last_lead.cpu().numpy()
        rec["grip"][t] = env.grip_cmd.cpu().numpy()
        rec["done"][t] = done
        ids = np.nonzero(done)[0]
        if len(ids):
            env.set_states(ids, starts(ids), task[ids])
            nz.reset(ids)
        if t % 100 == 0:
            print(f"step {t}/{T}: {time.time() - t0:.0f}s, episodes ended {int(rec['done'][:t + 1].sum())}, "
                  f"held {rec['held'][t].mean():.2f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **rec, task=task, test=test, noisy=noisy, tasks=np.array(tasks), policy=a.policy, layout=LAYOUT,
             occlude=OCCLUDE, cfg=json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(cfg).items()}))
    print(f"saved {a.out}: {T} steps x {N} environments in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
