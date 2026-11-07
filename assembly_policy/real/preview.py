"""Preview the policy from the real cell's state, in simulation: a snapshot of the real arm (joints, gripper) and the
tracked part (piper_policy.py snapshot writes it: one simulation state, the part in the simulation's world) is the
start of --episodes episodes on a GPU backend (default: the training simulator with the training run's options), each
with its own perception errors (--obs-noise-profile, as the evaluations), all at once. Prints the success rate and the
outcomes; --video renders the first --show episodes side by side (real time, 30 fps).

python -m assembly_policy.real.preview --policy runs/.../model_000400.pt --snapshot snap_R16.npz --video preview.mp4
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("ASSEMBLENIST_ROBOT", "piper")
os.environ.setdefault("ASSEMBLENIST_LAYOUT", "piper_real")

import numpy as np  # noqa: E402

from ..evaluate import TorchPolicy, env_config  # noqa: E402
from ..sim.gpu import BACKENDS, gpu_devices, make_env  # noqa: E402
from ..sim.gpu.base import NQ  # noqa: E402

# the training runs' simulator options (runs/piper_mit50_heldmix50/run.sh BASE)
TRAIN_KW = dict(geometry="sdfdcd", substeps=6, pgs=dict(contact_hertz=200.0, twist_friction=0.1, linear_slop=0.0002,
                                                        static_contact_erp=0.2, push_pass_friction=True))
PLAY_FPS = 30


def rollout(pol, task, state, n, cfg, backend, kw, keep=4):
    """n episodes from one state (or n states); returns success, safety, end step (-1: timeout), the first keep episodes' qpos at
    every step (T, keep, NQ) and the control step."""
    env = make_env(backend, [task], np.zeros(n, np.int64), cfg, **kw)
    states = state if state.ndim == 2 else np.repeat(state[None], n, 0)      # (one start for all, or one each)
    env.set_states(np.arange(n), states, np.zeros(n, np.int64))
    qpos = [env.backend.qpos[:keep].float().cpu().numpy().copy()]
    done_at = np.full(n, -1); success = np.zeros(n, bool); safety = np.zeros(n, bool)
    for t in range(env.horizon):
        _, done, info = env.step(pol(env))
        qpos.append(env.backend.qpos[:keep].float().cpu().numpy().copy())
        new = (done_at < 0) & done
        done_at[new] = t; success[new] = info["success"][new]; safety[new] = info["safety"][new]
        if (done_at >= 0).all():
            break
    env.close()
    return success, safety, done_at, np.stack(qpos), env.ecfg.control_dt


def render(task, qpos, success, done_at, dt, out, show, width, height, board_fixtures=True):
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw
    from ..viz.zoom_grid import scene_xml
    m = mujoco.MjModel.from_xml_string(scene_xml(task, board_fixtures))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, height, width)
    from ..sim.tasks import TASKS, scene_pose
    part_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "part")
    d.qpos[:NQ] = qpos[0, 0]; mujoco.mj_forward(m, d)
    part, fix = d.xpos[part_body].copy(), scene_pose(TASKS[task].fixture_scene)[0]   # (as viz/success_videos.py)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = 0.5*(part+fix)+[0.0, 0.0, 0.02]
    cam.distance = float(np.clip(1.3*np.linalg.norm(part-fix)+0.3, 0.35, 0.95))
    cam.azimuth, cam.elevation = 150.0, -35.0
    ends = [len(qpos)-1 if done_at[i] < 0 else done_at[i]+1 for i in range(show)]
    n_frames = int(max(ends)*dt*PLAY_FPS)+PLAY_FPS
    video = []
    for f in range(n_frames):
        tiles = []
        for i in range(show):
            k = min(int(f/PLAY_FPS/dt), ends[i])
            d.qpos[:NQ] = qpos[k, i]; mujoco.mj_forward(m, d)
            r.update_scene(d, cam)
            img = Image.fromarray(r.render()); dr = ImageDraw.Draw(img)
            label = f"{task} preview {i}  t {k*dt:.1f} s"
            if k == ends[i]:
                label += "  SUCCESS" if success[i] else "  timeout" if done_at[i] < 0 else "  FAILED"
            dr.rectangle([0, 0, int(dr.textlength(label))+10, 16], fill=(15, 17, 22))
            dr.text((5, 2), label, fill=(120, 255, 120) if k == ends[i] and success[i] else (255, 255, 255))
            tiles.append(np.asarray(img))
        video.append(np.concatenate(tiles, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(out, video, fps=PLAY_FPS, codec="libx264", quality=6, macro_block_size=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--snapshot", required=True, help="piper_policy.py snapshot's file (task, state)")
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--backend", default="mmp", choices=BACKENDS)
    ap.add_argument("--backend-kw", default=json.dumps(TRAIN_KW))
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--obs-noise", type=float, default=1.0)
    ap.add_argument("--obs-noise-profile", default="real_held")
    ap.add_argument("--force-clamp", type=float, default=50.0)
    ap.add_argument("--force-limit", type=float, default=65.0)
    ap.add_argument("--arm-kd-max", type=float, default=5.0)
    ap.add_argument("--deterministic", action="store_true", help="mean actions (default: sampled, as the evaluations)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--show", type=int, default=4, help="episodes in the video")
    ap.add_argument("--best", action="store_true", help="the video shows the fastest successful episodes (default: the first)")
    ap.add_argument("--zoom-video", default=None, help="a zoom-out video over every episode (viz/zoom_grid.py)")
    ap.add_argument("--save", default=None, help="save the rollouts (for zoom_server.py's replay, e.g. in piper_xyz)")
    ap.add_argument("--speed", type=float, default=0.5, help="the zoom video's simulated seconds per second")
    ap.add_argument("--board-fixtures", action="store_true", help="the other fixtures on the board, as in training "
                    "(default: a plain board with only the task's hole, as the real one)")
    ap.add_argument("--movable-tray", action="store_true", help="the snapshot's movable tray in the scene for a policy trained "
                    "without it (an insertion policy picking from the printed tray; evaluate.py's --movable-tray)")
    ap.add_argument("--task", default=None, help="another task than the snapshot's (e.g. Gl from a Gl-lift snapshot: the same state)")
    ap.add_argument("--width", type=int, default=480); ap.add_argument("--height", type=int, default=360)
    a = ap.parse_args()
    snap = np.load(a.snapshot)
    task, state = a.task or str(snap["task"]), np.asarray(snap["state"], float)
    device = gpu_devices(a.gpus)[0]
    pol = TorchPolicy(a.policy, [task], device, deterministic=a.deterministic, obs_noise=a.obs_noise, seed=a.seed,
                      noise_profile=a.obs_noise_profile)
    cfg = env_config(pol.args, 8)
    if a.movable_tray:              # (an insertion policy's part in the printed movable tray: the tray as a scene object only)
        cfg.movable_tray, cfg.kit_tray = True, False
    if not cfg.movable_tray:        # (a pick-up policy's movable tray replaces the fixed kitting trays)
        cfg.kit_tray = True
    elif "tray" in snap.files:      # (the tray's pose: 4 more state columns, as the banks have them; without them it is parked)
        state = np.r_[state, np.asarray(snap["tray"], float)]
    cfg.force_clamp, cfg.force_limit, cfg.arm_kd_max = a.force_clamp, a.force_limit, a.arm_kd_max
    kw = {} if a.backend == "mujoco" else dict(device=device, **json.loads(a.backend_kw))
    if not a.board_fixtures:
        if a.backend != "mmp":
            ap.error("a plain board (no --board-fixtures) needs the mmp backend (its obstacles option)")
        kw["obstacles"] = False
    keep = a.episodes if a.zoom_video or a.best or a.save else min(a.show, a.episodes)
    success, safety, done_at, qpos, dt = rollout(pol, task, state, a.episodes, cfg, a.backend, kw, keep)
    t = np.where(success, (done_at+1)*dt, np.nan)
    print(f"{task} from the snapshot: {success.sum()}/{a.episodes} succeeded ({safety.sum()} safety stops), "
          f"median time {np.nanmedian(t):.1f} s" if success.any() else f"{task} from the snapshot: 0/{a.episodes} succeeded")
    if a.video:
        if a.best:
            pick = np.argsort(np.where(success, done_at, 10**9), kind="stable")[:a.show]
            print("video episodes:", pick.tolist(), "times", [round((done_at[i]+1)*dt, 2) for i in pick])
            qv, sv, dv = qpos[:, pick], success[pick], done_at[pick]
        else:
            qv, sv, dv = qpos, success, done_at
        render(task, qv, sv, dv, dt, a.video, min(a.show, a.episodes), a.width, a.height, a.board_fixtures)
        print("video:", a.video)
    if a.save:
        from ..viz.zoom_grid import save_rollouts
        save_rollouts(a.save, task, qpos, success, done_at, dt, label=f"{Path(a.policy).parent.name} | ",
                      board_fixtures=a.board_fixtures)
        print("rollouts:", a.save)
    if a.zoom_video:
        from ..viz.zoom_grid import zoom_video
        n = zoom_video(task, qpos.astype(np.float32), success, done_at, dt, a.zoom_video, speed=a.speed,
                       label=f"{Path(a.policy).parent.name} | ", board_fixtures=a.board_fixtures)
        print(f"zoom video: {a.zoom_video} ({n} frames)")


if __name__ == "__main__":
    main()
