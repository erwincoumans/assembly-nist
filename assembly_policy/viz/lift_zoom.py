"""A zoom-out video (viz/zoom_grid.py) and/or saved rollouts (--save) of a policy: --episodes episodes of one task from its
evaluation bank's starts of --family (default: tray, the part in its slot in the movable tray, the tray wherever the
bank put it), each with its own perception errors, rolled out at once on a GPU backend (default: MMP with the training
options), then rendered with every episode's tray in place.

python -m assembly_policy.viz.lift_zoom --policy runs/piper_lift_tray_v6/model_000300.pt --task Gl-lift \
    --bank-dir banks/piper_lift_tray_v5 --episodes 16384 --out Gl_lift_zoom.mp4
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("ASSEMBLENIST_ROBOT", "piper")
os.environ.setdefault("ASSEMBLENIST_LAYOUT", "piper_real")

import numpy as np  # noqa: E402


def main():
    from ..evaluate import TorchPolicy, env_config
    from ..real.preview import TRAIN_KW, rollout
    from ..sim.env import _tray_mocap
    from ..sim.gpu import BACKENDS, gpu_devices
    from ..sim.gpu.base import PART_P
    from ..sim.resets import FAMILIES
    from ..sim.scene import PhysicsConfig, build_xml
    from .zoom_grid import zoom_video
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--task", default="Gl-lift")
    ap.add_argument("--bank-dir", required=True)
    ap.add_argument("--family", default="tray", help="the bank's starts of this family, or 'all'")
    ap.add_argument("--episodes", type=int, default=16384)
    ap.add_argument("--backend", default="mmp", choices=BACKENDS)
    ap.add_argument("--backend-kw", default=json.dumps(TRAIN_KW))
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--obs-noise", type=float, default=1.0)
    ap.add_argument("--obs-noise-profile", default="real_held")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=16384, help="episodes simulated at once")
    ap.add_argument("--speed", type=float, default=0.25, help="simulated seconds per video second")
    ap.add_argument("--zoom-s", type=float, default=20.0)
    ap.add_argument("--dist", type=float, default=1.25, help="the camera's distance (m)")
    ap.add_argument("--elevation", type=float, default=-40.0)
    ap.add_argument("--out", default=None, help="the zoom video (none: only --save)")
    ap.add_argument("--save", default=None, help="also save the rollouts (for zoom_server.py's replay, e.g. in piper_xyz)")
    a = ap.parse_args()
    b = np.load(Path(a.bank_dir) / f"{a.task}_eval.npz")
    keep = np.arange(len(b["family"])) if a.family == "all" else np.nonzero(b["family"] == FAMILIES.index(a.family))[0]
    rng = np.random.default_rng(a.seed)
    pick = keep[rng.integers(0, len(keep), a.episodes)]
    lift = a.task.endswith("-lift")                    # (a pick-up task: the movable tray; else the kitting trays)
    states = b["states"][pick]
    tray = b["tray"][pick] if lift else None
    device = gpu_devices(a.gpus)[0]
    pol = TorchPolicy(a.policy, [a.task], device, deterministic=a.deterministic, obs_noise=a.obs_noise, seed=a.seed,
                      noise_profile=a.obs_noise_profile)
    cfg = env_config(pol.args, 8)
    cfg.movable_tray, cfg.kit_tray = (True, False) if lift else (False, True)
    kw = {} if a.backend == "mujoco" else dict(device=device, **json.loads(a.backend_kw))
    # (in chunks of --chunk episodes; MMP before 2026-11-04 dropped compound pairs past a fixed 1M, which failed every
    # Gl-lift episode of a batch above ~2048 worlds)
    out = []
    for c in range(0, a.episodes, a.chunk):
        sl = slice(c, min(c+a.chunk, a.episodes))
        st = np.c_[states[sl], tray[sl]] if lift else states[sl]
        out.append(rollout(pol, a.task, st, sl.stop-sl.start, cfg, a.backend, kw, sl.stop-sl.start))
        print(f"  episodes {sl.stop}/{a.episodes}: {out[-1][0].sum()} succeeded", flush=True)
    dt = out[0][4]
    T = max(len(o[3]) for o in out)
    pad = lambda q: np.concatenate([q, np.repeat(q[-1:], T-len(q), 0)]) if len(q) < T else q    # (ended: last pose)
    success, safety, done_at = (np.concatenate([o[i] for o in out]) for i in range(3))
    qpos = np.concatenate([pad(o[3]) for o in out], 1)
    t = (done_at+1)*dt
    print(f"{a.task}: {success.sum()}/{a.episodes} succeeded, {safety.sum()} safety stops, median time "
          f"{np.median(t[success]):.2f} s", flush=True)
    label = f"{Path(a.policy).parent.name} ({a.backend}) | "
    if lift:
        xml = build_xml(a.task, PhysicsConfig(movable_tray=True), visual=True)
        look = qpos[0, :, PART_P].mean(0)+[0.0, 0.0, 0.11]
        show = dict(label=label, xml=xml, mocap=_tray_mocap(tray)[:, None, :], look=look, dist=a.dist, elevation=a.elevation)
    else:                                              # (the training scene, the camera of success_videos.py)
        show = dict(label=label)
    if a.save:
        from .zoom_grid import save_rollouts
        save_rollouts(a.save, a.task, qpos, success, done_at, dt, **show)
        print("rollouts:", a.save, flush=True)
    if a.out:
        n = zoom_video(a.task, qpos.astype(np.float32), success, done_at, dt, a.out, speed=a.speed, zoom_s=a.zoom_s, **show)
        print(f"zoom video: {a.out} ({n} frames)")


if __name__ == "__main__":
    main()
