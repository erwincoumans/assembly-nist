"""Per-episode state dumps of a policy's evaluation episodes, for rendering the wrist camera offline (its images, depth
and part masks, with the part's exact pose as the label): one npz per episode with, per control step (25 Hz), the arm's
and fingers' joints and the part's pose. Starts from the evaluation banks (by default the families in which the policy
grasps the part, or starts with it grasped); the policy perceives as it was trained (rl/obs_noise.py).

python -m assembly_policy.inhand.dump --robot piper --layout piper_real --policy runs/<run>/model.pt \
    --bank-dir <banks> --backend mmp --backend-kw '<as trained>' --out <data>/inhand/episodes/<name>
(--backend mujoco: the CPU reference simulation, slow; the policies are trained in mmp)

Poses are 4x4 in the arm's world: its base at (0, 0, base_height), unrotated (the layout's frame, layout.py; the
simulation's world is the nominal board's, and sim_to_arm maps it there). Per episode, ep_<k>_<task>_<family>.npz:
  t (T+1,)             seconds since the episode's start (row i: the state before control step i; the last row, after
                       the last step)
  q (T+1, 8)           joint1..joint6 [rad], finger_joint1, finger_joint2 [m, each finger 0 closed .. 0.035 open]
  part_T (T+1, 4, 4)   the task's part: the scene's only movable part (the other fixtures' parts are absent)
  tcp_T (T+1, 4, 4)    the simulation's TCP (the fingertips' centre), to check forward kinematics against
  grip_cmd (T+1,)      the gripper's command (each finger's opening, m)
  held (T+1,)          the policy's perception takes the part as grasped
  seen (T+1,)          the perception model's camera sees the part (not held, beyond OCCLUDE of the TCP)
  fixture_T, goal_T    (4, 4): the task's fixture; the part's pose at success
  base_T (4, 4), sim_to_arm (4, 4), base_height
  task, part_asset and fixture_asset (assets/meshes/<stem>.obj), family, bank_index, layout, steps, success, safety,
  control_dt, policy
index.json: the run's settings and the episodes. A later run of the same policy into the same directory adds to it.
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
from ..rl.obs_noise import OCCLUDE, PROFILES
from ..sim.gpu import BACKENDS, make_env
from ..sim.layout import BASE_POS, BASE_ROT, LAYOUT, load_layout
from ..sim.resets import FAMILIES
from ..sim.robot import ARM_DOF, quat_to_mat
from ..sim.robot_spec import ROBOT
from ..sim.tasks import BANK_DIR, TASKS, goal_pose, resolve_tasks, scene_pose

JOINTS = tuple(f"joint{i + 1}" for i in range(ARM_DOF)) + ("finger_joint1", "finger_joint2")


def frames(p, R):
    """(n, 3), (n, 3, 3) -> (n, 4, 4)."""
    T = np.zeros((len(p), 4, 4))
    T[:, :3, :3], T[:, :3, 3], T[:, 3, 3] = R, p, 1.0
    return T


def qpos(env):
    """(N, nq): the environments' joint positions (the CPU reference's state, or a GPU backend's)."""
    if hasattr(env, "backend"):
        return env.backend.qpos.cpu().numpy()
    return env.state[:, 1:1 + ROBOT.n_q]


def numpy(v):
    return v.cpu().numpy() if torch.is_tensor(v) else np.asarray(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default=None, help="(read before the simulation modules load)")
    ap.add_argument("--layout", default=LAYOUT, help="(read before the simulation modules load)")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True, help="a directory")
    ap.add_argument("--bank-dir", default=BANK_DIR)
    ap.add_argument("--backend", default="mmp", choices=BACKENDS)
    ap.add_argument("--backend-kw", default="{}")
    ap.add_argument("--tasks", default=None, help="default: the policy's")
    ap.add_argument("--families", default="loose,pickup,tray,inhand", help=f"reset families, of {FAMILIES}")
    ap.add_argument("--episodes", type=int, default=32, help="per task")
    ap.add_argument("--obs-noise", type=float, default=1.0)
    ap.add_argument("--obs-noise-profile", default="real", choices=PROFILES)
    ap.add_argument("--force-clamp", type=float, default=None, help="default: the policy's")
    ap.add_argument("--force-limit", type=float, default=None, help="default: the policy's")
    ap.add_argument("--device", default=None, help="default: cpu for mujoco, else cuda:0")
    ap.add_argument("--nthread", type=int, default=8, help="(mujoco)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    old = json.loads((out / "index.json").read_text()) if (out / "index.json").exists() else None
    if old is not None and old["policy"] != a.policy:
        raise ValueError(f"{out} holds episodes of {old['policy']}, not {a.policy}")
    first = len(old["episodes"]) if old else 0
    dev = a.device or ("cpu" if a.backend == "mujoco" else "cuda:0")
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    probe = TorchPolicy(a.policy, ["R4"], "cpu")
    tasks = resolve_tasks(a.tasks or probe.args.get("tasks", "all20"))
    fams = [FAMILIES.index(f) for f in a.families.split(",")]
    entries = []                                    # (task index, bank index, family, start state)
    for k, t in enumerate(tasks):
        b = np.load(Path(a.bank_dir) / f"{t}_eval.npz")
        idx = np.nonzero(np.isin(b["family"], fams))[0]
        for i in rng.choice(idx, a.episodes, replace=len(idx) < a.episodes) if len(idx) else []:
            entries.append((k, int(i), int(b["family"][i]), b["states"][i]))
    task = np.array([e[0] for e in entries])
    N = len(entries)

    pol = TorchPolicy(a.policy, tasks, dev, obs_noise=a.obs_noise, seed=a.seed, noise_profile=a.obs_noise_profile)
    cfg = env_config(pol.args, nthread=a.nthread)
    if a.force_clamp is not None:
        cfg.force_clamp = a.force_clamp
    if a.force_limit is not None:
        cfg.force_limit = a.force_limit
    kw = {} if a.backend == "mujoco" else dict(device=dev, **json.loads(a.backend_kw))
    env = make_env(a.backend, tasks, task, cfg, **kw)
    env.set_states(np.arange(N), np.stack([e[3] for e in entries]), task)

    _, _, lay = load_layout(LAYOUT)
    s2a = np.asarray(lay.get("board_world", np.eye(4)), float)
    base_T = s2a @ frames(BASE_POS[None], BASE_ROT[None])[0]          # (0, 0, base_height), unrotated
    H = int(round(max(cfg.horizon_s, cfg.nut_horizon_s) / cfg.control_dt))
    rq = np.zeros((H + 1, N, ARM_DOF + 2), np.float32)
    rpart, rtcp_p = np.zeros((H + 1, N, 7), np.float32), np.zeros((H + 1, N, 3), np.float32)
    rtcp_R = np.zeros((H + 1, N, 3, 3), np.float32)
    rgrip, rheld = np.zeros((H + 1, N), np.float32), np.zeros((H + 1, N), bool)
    done_at = np.full(N, -1); success = np.zeros(N, bool); safety = np.zeros(N, bool)
    t0 = time.time()
    for t in range(H + 1):
        o, qp = env.observe(), qpos(env)
        rq[t], rpart[t] = qp[:, :ARM_DOF + 2], qp[:, ARM_DOF + 2:ARM_DOF + 9]
        rtcp_p[t], rtcp_R[t], rgrip[t] = o["tcp_p"], o["tcp_R"], numpy(env.grip_cmd)
        if t == H or (done_at >= 0).all():
            break
        act = pol(env)                                  # (the perception's step: sightings, grasps)
        rheld[t] = numpy(pol.noise.held) if pol.noise is not None else False
        _, done, info = env.step(act)
        newly = (done_at < 0) & done                    # finished episodes keep stepping, unrecorded
        done_at[newly] = t; success[newly] = info["success"][newly]; safety[newly] = info["safety"][newly]
        if t % 50 == 0:
            print(f"step {t}: {time.time() - t0:.0f}s, {int((done_at >= 0).sum())}/{N} episodes done", flush=True)
    done_at[done_at < 0] = t - 1
    env.close()

    out.mkdir(parents=True, exist_ok=True)
    index = old["episodes"] if old else []
    for e, (k, i, fam, _) in enumerate(entries):
        n = done_at[e] + 2
        tk = TASKS[tasks[k]]
        held = rheld[:n, e].copy(); held[-1] = held[-2]
        part_T = s2a @ frames(rpart[:n, e, :3], quat_to_mat(rpart[:n, e, 3:].astype(float)))
        tcp_T = s2a @ frames(rtcp_p[:n, e], rtcp_R[:n, e])
        seen = ~held & (np.linalg.norm(rpart[:n, e, :3] - rtcp_p[:n, e], axis=1) > OCCLUDE)
        fp, fq = scene_pose(tk.fixture_scene)
        gp, gq = goal_pose(tk)
        name = f"ep_{first + e:04d}_{tk.name}_{FAMILIES[fam]}.npz"
        np.savez_compressed(out / name, t=np.arange(n) * cfg.control_dt, q=rq[:n, e], part_T=part_T, tcp_T=tcp_T,
                            grip_cmd=rgrip[:n, e], held=held, seen=seen,
                            fixture_T=s2a @ frames(fp[None], quat_to_mat(fq[None]))[0],
                            goal_T=s2a @ frames(gp[None], quat_to_mat(gq[None]))[0],
                            base_T=base_T, sim_to_arm=s2a, base_height=base_T[2, 3], task=tk.name,
                            part_asset=tk.part_asset, fixture_asset=tk.fixture_asset, family=FAMILIES[fam],
                            bank_index=i, layout=LAYOUT, steps=n - 1, success=success[e], safety=safety[e], control_dt=cfg.control_dt, policy=a.policy)
        index.append(dict(file=name, task=tk.name, family=FAMILIES[fam], bank_index=i, steps=int(n - 1),
                          success=bool(success[e]), safety=bool(safety[e]), held_steps=int(held.sum()),
                          hidden_held_steps=int((held & ~seen).sum())))
    meta = dict(policy=a.policy, layout=LAYOUT, robot=ROBOT.name, backend=a.backend, backend_kw=json.loads(a.backend_kw),
                obs_noise=a.obs_noise, obs_noise_profile=a.obs_noise_profile, occlude=OCCLUDE, families=a.families,
                bank_dir=a.bank_dir, seed=a.seed, control_dt=cfg.control_dt, force_clamp=cfg.force_clamp,
                force_limit=cfg.force_limit, joints=JOINTS, base_T=base_T.tolist(), sim_to_arm=s2a.tolist(),
                success=float(np.mean([e["success"] for e in index])), safety=float(np.mean([e["safety"] for e in index])),
                episodes=index)
    (out / "index.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {N} episodes to {out} in {time.time() - t0:.0f}s: success {success.mean():.3f}, "
          f"safety {safety.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
