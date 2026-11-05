"""Evaluation protocol (as described in the AlphaNIST paper, Fig. 7): frozen mixed-reset evaluation bank, uniform within each task,
5 seeds x 32 trials per task, success = full assembly within 15 s without a simultaneous safety failure.
Actions are sampled from the policy (as in the paper) or, with --deterministic, the policy mean.

python -m assembly_policy.evaluate --policy runs/<run>/model_010000.pt --out runs/<run>/eval/model_010000.json
python -m assembly_policy.evaluate --policy checkpoints/e8192_it12500.pt --backend mjwarp --out eval_mjwarp.json   # on the GPU
"""
from __future__ import annotations

import os
import sys

if "--robot" in sys.argv[:-1]:      # the simulation modules' robot (sim/robot_spec.py), set before they load
    os.environ["ASSEMBLENIST_ROBOT"] = sys.argv[sys.argv.index("--robot") + 1]
if "--layout" in sys.argv[:-1]:     # and where it stands relative to the board (sim/layout.py)
    os.environ["ASSEMBLENIST_LAYOUT"] = sys.argv[sys.argv.index("--layout") + 1]

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .rl.nets import ActorCritic, StudentActor
from .rl.obs import PointTables
from .rl.obs_noise import ObsNoise
from .sim.resets import FAMILIES
from .sim.env import HISTORY, PROPRIO_DIM, EnvConfig, parse_scales
from .sim.layout import LAYOUT
from .sim.robot_spec import ROBOT
from .sim.gpu import BACKENDS, gpu_devices, make_env
from .sim.tasks import BANK_DIR, resolve_tasks


def env_config(args, nthread=4):
    """The EnvConfig a checkpoint was trained with. Checkpoints store it as args["env"]; checkpoints of the original
    reproduction runs stored a few individual settings instead (everything else had today's defaults)."""
    if "env" in args:
        env = dict(args["env"])
        env["action_scale_joints"] = tuple(env.get("action_scale_joints") or ())
        return EnvConfig(**{**env, "nthread": nthread})
    legacy = {k: args[k] for k in ("fine_families", "fine_sdf_initpoints", "fine_sdf_iterations", "grip_close",
                                   "action_scale", "cost_coef") if k in args}
    legacy["action_scale_joints"] = parse_scales(args.get("action_scale_joints", ""))
    return EnvConfig(nthread=nthread, **legacy)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def evaluate(policy, tasks, bank_dir, cfg, seeds=(0, 1, 2, 3, 4), trials=32, backend="mujoco", backend_kw=None,
             families=None):
    """Roll out `trials` evaluation-bank starts per task and seed; returns overall / per-task / per-family success.
    backend: the simulator (sim/gpu.BACKENDS), with its keyword arguments backend_kw. families: only these reset
    families' starts (the tasks whose banks have none of them are left out)."""
    banks = [dict(np.load(Path(bank_dir) / f"{t}_eval.npz")) for t in tasks]
    if families:
        keep = [FAMILIES.index(f) for f in families]
        banks = [{k: v[np.isin(b["family"], keep)] for k, v in b.items()} for b in banks]
        tasks = [t for t, b in zip(tasks, banks) if len(b["states"])]
        banks = [b for b in banks if len(b["states"])]
    entries = []  # (seed, task, idx)
    for s in seeds:
        rng = np.random.default_rng(10_000 + s)
        for k, b in enumerate(banks):
            for i in rng.integers(0, len(b["states"]), trials):
                entries.append((s, k, i))
    E = np.array(entries)
    N = len(E)
    env = make_env(backend, tasks, E[:, 1], cfg, **(backend_kw or {}))
    states = np.stack([banks[k]["states"][i] for _, k, i in E])
    if cfg.movable_tray:            # each state's tray pose as 4 more columns (set_states takes them off); parked without one
        from .sim.movable_tray import PARKED
        parked = [PARKED.x, PARKED.y, PARKED.yaw, PARKED.base_z]
        states = np.concatenate([states, np.stack([banks[k]["tray"][i] if "tray" in banks[k] else parked
                                                   for _, k, i in E])], 1)
    env.set_states(np.arange(N), states, E[:, 1])
    fam = np.array([banks[k]["family"][i] for _, k, i in E])
    done_at = np.full(N, -1); success = np.zeros(N, bool); safety = np.zeros(N, bool)
    torch.manual_seed(0)
    for t in range(env.horizon):
        _, done, info = env.step(policy(env))
        newly = (done_at < 0) & done          # finished episodes keep stepping but their outcome is frozen
        done_at[newly] = t; success[newly] = info["success"][newly]; safety[newly] = info["safety"][newly]
        if (done_at >= 0).all():
            break
    env.close()
    per_seed = [success[E[:, 0] == s].mean() for s in seeds]
    res = dict(overall=dict(mean=float(np.mean(per_seed)), std=float(np.std(per_seed)), per_seed=[float(x) for x in per_seed],
                            wilson95=wilson(int(success.sum()), N), n=N, safety=float(safety.mean())),
               per_task={}, per_family={})
    for k, t in enumerate(tasks):
        m = E[:, 1] == k
        ps = [success[m & (E[:, 0] == s)].mean() for s in seeds]
        res["per_task"][t] = dict(mean=float(np.mean(ps)), std=float(np.std(ps)), per_seed=[float(x) for x in ps], n=int(m.sum()),
                                  by_family={f: float(success[m & (fam == i)].mean()) if (m & (fam == i)).any() else None
                                             for i, f in enumerate(FAMILIES)})
    for i, f in enumerate(FAMILIES):
        m = fam == i
        res["per_family"][f] = dict(mean=float(success[m].mean()) if m.any() else None, n=int(m.sum()))
    return res


class TorchPolicy:
    """A trained checkpoint as a callable env -> actions (actor only)."""

    def __init__(self, ckpt, tasks, device="cpu", deterministic=False, obs_noise=0.0, seed=0, noise_profile="basic"):
        d = torch.load(ckpt, map_location=device, weights_only=False)
        a = d["args"]
        if a.get("robot", "panda") != ROBOT.name:
            raise ValueError(f"{ckpt} is a {a.get('robot', 'panda')} policy; the simulation's robot is {ROBOT.name} "
                             f"(--robot or $ASSEMBLENIST_ROBOT)")
        if a.get("layout", "nominal") != LAYOUT:
            print(f"note: {ckpt} was trained in layout {a.get('layout', 'nominal')!r}; evaluating in {LAYOUT!r}", flush=True)
        # point tables are sampled per training-task index: build them for the training task list and map the
        # environment's task indices (any subset, any order) onto it
        train_tasks = resolve_tasks(a.get("tasks", "all20"))
        train_tasks += [t for t in tasks if t not in train_tasks]    # (tasks it never saw: their tables after, the rest as trained)
        self.pts = PointTables(train_tasks, a["n_part"], a["n_fix"], a["n_grip"], device=device)
        self.remap = torch.as_tensor([train_tasks.index(t) for t in tasks], device=device)
        self.student = a.get("student")          # (a distilled recurrent student, distill.py: its hidden state per env)
        if self.student:
            self.model = StudentActor(self.pts.n_pts, HISTORY * PROPRIO_DIM, ROBOT.act_dim, extra_dim=self.student["extra_dim"],
                                      gru=self.student["gru"]).to(device)
            self.model.load_state_dict(d["model"]); self.model.eval()
        else:
            self.model = ActorCritic(self.pts.n_pts, proprio_dim=HISTORY * PROPRIO_DIM, act_dim=ROBOT.act_dim,
                                     max_std=a.get("max_std", 2.0), min_std=a.get("min_std", 1e-3)).to(device)
            actor = {k: v for k, v in d["model"].items() if not k.startswith(("critic.", "priv_norm."))}
            self.model.load_state_dict(actor, strict=False); self.model.eval()
        self.h, self._h_env = None, None
        self.dev, self.args, self.deterministic = device, a, deterministic
        self.it, self.transitions = d.get("it"), d.get("transitions")
        self.obs_noise, self.seed, self.noise, self._env = obs_noise, seed, None, None
        self.noise_profile = noise_profile

    @torch.no_grad()
    def __call__(self, env):
        o = env.observe_torch() if hasattr(env, "observe_torch") else env.observe()
        f = lambda k, dt=torch.float32: torch.as_tensor(o[k], dtype=dt, device=self.dev)
        ob = dict(part_p=f("part_p"), part_q=f("part_q"), tcp_p=f("tcp_p"), tcp_R=f("tcp_R"), finger=f("finger"))
        if self.obs_noise > 0:
            if env is not self._env:        # (an evaluation's environments: one episode each, new errors)
                self._env, self.seed = env, self.seed + 1
                self.noise = ObsNoise(len(ob["part_p"]), self.obs_noise, self.dev, self.seed, self.noise_profile)
            ob = self.noise(ob)
        pts = self.pts(self.remap[f("task", torch.long)], f("tcp_p"), f("tcp_R"), ob["part_p"], ob["part_q"],
                       f("finger"), ob.get("fix_off"), f("tray") if "tray" in o else None)
        # (an environment that went unstable has ended as a safety failure; its non-finite state must not stop the rest)
        pts, prop = torch.nan_to_num(pts, 0.0, 0.0, 0.0), torch.nan_to_num(f("proprio"), 0.0, 0.0, 0.0)
        if self.student:
            if env is not self._h_env or self.h is None or len(self.h) != len(pts):   # (new episodes)
                self._h_env, self.h = env, self.model.init_h(len(pts), self.dev)
            mean, self.h = self.model.step(pts, prop, student_extra(self.noise, len(pts), self.dev), self.h)
            dist = torch.distributions.Normal(mean, self.model.std().expand_as(mean))
        else:
            dist = self.model.dist(pts, prop)
        return (dist.mean if self.deterministic else dist.sample()).cpu().numpy()


def student_extra(noise, n, device):
    """A student's extra inputs (rl/nets.py StudentActor): the perception's grasp flag (zero without a real profile)."""
    held = getattr(noise, "held", None) if noise is not None else None
    return (held.float() if held is not None else torch.zeros(n, device=device))[:, None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="checkpoint (model_*.pt)")
    ap.add_argument("--robot", default=ROBOT.name, choices=("panda", "piper"), help="the checkpoint's robot")
    ap.add_argument("--layout", default=LAYOUT, help="where the robot stands (sim/layout.py; default: $ASSEMBLENIST_LAYOUT "
                    "or nominal); a policy may be evaluated in another layout than its training's")
    ap.add_argument("--tasks", default="all20")
    ap.add_argument("--bank-dir", default=str(BANK_DIR))
    ap.add_argument("--nthread", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--device", default=None, help="policy device (default: cpu for mujoco, else cuda)")
    ap.add_argument("--backend", default="mujoco", choices=BACKENDS, help="simulator (GPU backends: sim/gpu)")
    ap.add_argument("--gpus", default="0", help="the GPU of a GPU backend (one: 0, 1, ...)")
    ap.add_argument("--backend-kw", default="{}", help='JSON options of the GPU backend, e.g. \'{"geometry": "mjfit"}\'')
    ap.add_argument("--seeds", type=int, default=5, help="evaluation seeds (paper: 5)")
    ap.add_argument("--trials", type=int, default=32, help="trials per task and seed (paper: 32)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kit-tray", action="store_true", help="with the kitting trays (for a policy trained without them)")
    ap.add_argument("--families", default="", help="only these reset families' starts (comma separated, e.g. tray)")
    ap.add_argument("--movable-tray", action="store_true",
                    help="with the movable tray at each bank state's place (for a policy trained without it; the lift3 tasks)")
    ap.add_argument("--horizon-s", type=float, default=None, help="episode length [s] (default: the policy's training's)")
    ap.add_argument("--obs-noise", type=float, default=0.0,
                    help="scale of the perception errors on the policy's observed poses (rl/obs_noise.py)")
    ap.add_argument("--obs-noise-profile", default="basic", choices=("basic", "real", "real_lock", "real_start", "real_held"), help="their model (rl/obs_noise.py)")
    ap.add_argument("--force-limit", type=float, default=None,
                    help="the TCP force that ends an episode as unsafe [N] (default: the policy's training value)")
    ap.add_argument("--force-clamp", type=float, default=None, help="the TCP force clamp [N] (default: the policy's)")
    ap.add_argument("--clamp-near-z", type=float, default=None,
                    help="the force clamp only near contact: the TCP below this world z, ... (env.py; 0: always)")
    ap.add_argument("--arm-kd-max", type=float, default=None, help="the arm's damping cap (default: the policy's)")
    ap.add_argument("--deterministic", action="store_true", help="mean actions (default: sampled, as in the paper)")
    a = ap.parse_args()
    tasks = resolve_tasks(a.tasks)
    sim_device = gpu_devices(a.gpus)
    if len(sim_device) != 1:
        ap.error("--gpus: an evaluation simulates on one GPU")
    sim_device = sim_device[0]
    device = a.device or ("cpu" if a.backend == "mujoco" else sim_device)
    pol = TorchPolicy(a.policy, tasks, device, deterministic=a.deterministic, obs_noise=a.obs_noise,
                      noise_profile=a.obs_noise_profile)
    cfg = env_config(pol.args, a.nthread)
    if a.kit_tray:
        cfg.kit_tray = True
    if a.movable_tray:
        cfg.movable_tray, cfg.kit_tray = True, False
    if a.horizon_s is not None:
        cfg.horizon_s = a.horizon_s
    if a.force_limit is not None:
        cfg.force_limit = a.force_limit
    if a.force_clamp is not None:
        cfg.force_clamp = a.force_clamp
    if a.clamp_near_z is not None:
        cfg.clamp_near_z = a.clamp_near_z
    if a.arm_kd_max is not None:
        cfg.arm_kd_max = a.arm_kd_max
    families = [f for f in a.families.split(",") if f] or None
    if families:
        tasks = [t for t in tasks if any(np.isin(np.load(Path(a.bank_dir) / f"{t}_eval.npz")["family"],
                                                 [FAMILIES.index(f) for f in families]))]
        pol = TorchPolicy(a.policy, tasks, device, deterministic=a.deterministic, obs_noise=a.obs_noise,
                      noise_profile=a.obs_noise_profile)
    kw = {} if a.backend == "mujoco" else dict(device=sim_device, **json.loads(a.backend_kw))
    t0 = time.time()
    res = evaluate(pol, tasks, a.bank_dir, cfg, seeds=tuple(range(a.seeds)), trials=a.trials, backend=a.backend, backend_kw=kw,
                   families=families)
    res["meta"] = dict(policy=str(a.policy), tasks=tasks, bank_dir=str(a.bank_dir), deterministic=a.deterministic,
                       backend=a.backend, backend_kw=json.loads(a.backend_kw), families=families, obs_noise=a.obs_noise, obs_noise_profile=a.obs_noise_profile, wall_s=round(time.time() - t0, 1),
                       iteration=pol.it, transitions=pol.transitions,
                       env={k: v for k, v in dataclasses.asdict(cfg).items() if k != "nthread"})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(overall=res["overall"], per_family=res["per_family"])))


if __name__ == "__main__":
    main()
