"""The live zoom view's worker (piper_xyz's "Zoom view" window, piper_zoom.py): many rollouts of one task at once,
replayed in a loop, rendered as a grid of tiles (viz/zoom_grid.py) for whatever view the window asks for, into shared
memory. Run as a subprocess on its own GPU (CUDA_VISIBLE_DEVICES), never by hand:

python -m assembly_policy.viz.zoom_server --ctrl NAME --frames NAME --max-w 1920 --max-h 1080

Commands, one JSON object a line on stdin:
  {"cmd": "replay", "path": rollouts.npz}               the rollouts of zoom_grid.save_rollouts (lift_zoom/preview --save)
  {"cmd": "live", "task", "policy", "episodes", "q", "gap", "part": tracker name, "part_T": 4x4, "tray_T": 4x4 or null,
   "deterministic": bool, "seed"}                        rollouts from the real cell's state (as piper_policy.py snapshot:
                                                         q the model's joints, part_T and tray_T in the arm's world)
  {"cmd": "quit"}
Replies, one JSON object a line on stdout: {"status": text} while busy, {"ready": ..., "side", "n", "succeeded", "task",
"label", "tile_aspect", "seconds"} when the grid is there, {"error": text}.

Shared memory (created by the window):
  ctrl   float64[16]: [view number, x, y (the view's top left, in tiles: column, row), k (tiles across), width, height,
                       speed (simulated s per s), paused, restart number]
  frames float64[8] header [frame number, slot, width, height, t (s), succeeded, ended, outcomes shown] then two slots of
         max_w * max_h * 3 bytes (RGB): the window reads the slot of the newest frame.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time

os.environ.setdefault("ASSEMBLENIST_ROBOT", "piper")
os.environ.setdefault("ASSEMBLENIST_LAYOUT", "piper_real")

import numpy as np  # noqa: E402

HEADER = 8
FPS = 30.0
_LEVELS = {}            # (model key, grid side) -> the levels: kept for the next rollouts of the same scene (the last two)


def say(**kw):
    print(json.dumps(kw), flush=True)


class Grid:
    """Rollouts on the GPU, and the levels that render them."""

    def __init__(self, task, qpos, success, done_at, dt, label="", xml=None, mocap=None, look=None, dist=None,
                 elevation=-35.0, board_fixtures=True, done=0.995, hold_s=1.0, camera=None):
        import torch
        from .zoom_grid import LEVELS, Level, build_model, grid_order, model_key
        T, N, nq = qpos.shape
        side = int(math.ceil(math.sqrt(N)));side += side % 2
        key = (model_key(task, qpos[0, 0], xml, look, dist, elevation, board_fixtures, camera), side)
        levels = _LEVELS.pop(key, None)
        # (cached levels may not all be built yet: then the model is needed for the rest, as for new ones)
        mjm = None if levels and all(L is not None for L in levels) else build_model(task, qpos[0, 0], xml, look, dist, elevation,
                                                                                         board_fixtures, camera)
        assert mjm is None or mjm.nq == nq, (mjm.nq, nq)
        pad = side*side-N
        self.q = torch.as_tensor(np.concatenate([qpos, np.repeat(qpos[:, :1], pad, 1)], 1) if pad else qpos,
                                 dtype=torch.float32, device="cuda")
        end = np.where(done_at >= 0, done_at+1, T-1)
        self.end = torch.as_tensor(np.concatenate([end, np.zeros(pad, int)]), device="cuda")
        self.succ = torch.as_tensor(np.concatenate([success, np.zeros(pad, bool)]), device="cuda")
        self.real = torch.as_tensor(np.arange(side*side) < N, device="cuda")
        if mocap is not None and pad:
            mocap = np.concatenate([mocap, np.repeat(mocap[:1], pad, 0)], 0)
        if levels:                  # (the same scene and grid as before: only the episodes' tray poses change)
            for L in levels:
                if L is not None:
                    L.reuse(mocap)
        else:                       # (built when first needed, or one a frame in the background: build_next)
            levels = [None]*len(LEVELS)
        order = grid_order(side)
        self.make = lambda i: Level(mjm, mjm.ncam-1, LEVELS[i][0], LEVELS[i][1], min(LEVELS[i][2] or side, side), order,
                                    side, mocap)
        self.levels = levels
        _LEVELS[key] = levels
        while len(_LEVELS) > 2:
            _LEVELS.pop(next(iter(_LEVELS)))
        self.T, self.N, self.side, self.dt, self.task, self.label = T, N, side, dt, task, label
        sim_end = min(float(torch.quantile(self.end[:N].float(), done))*dt+1.0, float(self.end[:N].max())*dt)
        self.loop = sim_end+hold_s                          # (a loop, simulated seconds: the episodes end, then hold)
        self.sim_end = sim_end
        self.tile_aspect = LEVELS[0][0]/LEVELS[0][1]

    def specs(self):
        """The levels as pick_level wants them (built or not)."""
        from types import SimpleNamespace
        from .zoom_grid import LEVELS
        return [L if L is not None else SimpleNamespace(W=W, H=H, g=min(g or self.side, self.side), side=self.side)
                for L, (W, H, g) in zip(self.levels, LEVELS)]

    def build_next(self):
        """One level not built yet (the background, between frames); False when all are."""
        for i, L in enumerate(self.levels):
            if L is None:
                self.levels[i] = self.make(i)
                return True
        return False

    def info(self):
        return dict(ready=True, side=self.side, n=self.N, succeeded=int(self.succ[:self.N].sum()), task=self.task,
                    label=self.label, tile_aspect=self.tile_aspect, seconds=self.sim_end)

    def frame(self, t, x, y, k, w, h, known=False):
        """The view at simulated time t (looped): (h, w, 3) uint8 on the GPU, succeeded and ended so far. known: every
        tile framed by its outcome (after the first full pass), else only the episodes that have ended."""
        import torch
        from .zoom_grid import pick_level, view_at
        t = min(t % self.loop, self.sim_end)
        step = min(int(round(t/self.dt)), self.T-1)
        idx = torch.minimum(self.end, torch.tensor(step, device="cuda"))
        qnow = self.q[idx, torch.arange(self.side*self.side, device="cuda")]
        ended = (self.end <= step) & self.real
        ky = k*(h/w)*self.tile_aspect
        specs = self.specs()
        i = next(j for j, L in enumerate(specs) if L is pick_level(specs, k, ky, w))
        if self.levels[i] is None:
            self.levels[i] = self.make(i)
        lvl = self.levels[i]
        g = lvl.g
        origin = (math.floor(y+ky/2-g/2), math.floor(x+k/2-g/2))      # (the block around the view's centre)
        img = view_at(lvl.render(qnow, (ended | known) & self.real, self.succ, origin), lvl, x, y, k, w, h)
        return img, int((ended & self.succ).sum()), int(ended.sum()), t


def warm_up():
    """Load the renderer's GPU kernels now (a tiny scene), not on the first rollouts' frame."""
    try:
        import mujoco
        import mujoco_warp as mjw
        m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos="0 0 2"/><camera name="c" pos="0 -1 .5" '
                                           'xyaxes="1 0 0 0 .5 1"/><geom type="box" size=".1 .1 .1"/></worldbody></mujoco>')
        mm, d = mjw.put_model(m), mjw.make_data(m, nworld=1)
        rc = mjw.create_render_context(m, nworld=1, cam_res=(32, 18), render_rgb=True, render_depth=False, cam_active=[0],
                                       use_shadows=True)
        mjw.kinematics(mm, d);mjw.camlight(mm, d);mjw.refit_bvh(mm, d, rc);mjw.render(mm, d, rc)
        import torch
        torch.zeros(1, device="cuda")
        from .zoom_grid import view_at  # noqa: F401
    except Exception as e:      # (only a warm-up)
        print("warm-up:", e, file=sys.stderr, flush=True)


def cell_state(c):
    """A live command's simulation state (as piper_policy.py snapshot) and the tray ([x, y, yaw, base_z] or None)."""
    from ..real.perception import arm_to_sim, printed_to_mesh
    from ..sim.gpu.base import NQ, NV
    from ..sim.robot import mat_to_quat
    T = arm_to_sim()
    M = T@printed_to_mesh(np.asarray(c["part_T"], float), c["part"])
    tray = None
    if c.get("tray_T") is not None:
        Mt = T@np.asarray(c["tray_T"], float)
        tray = np.array([Mt[0, 3], Mt[1, 3], np.arctan2(Mt[1, 0], Mt[0, 0]), Mt[2, 3]])
        from ..sim.movable_tray import TrayPose, snap_to_slot     # (a part seen in its slot starts exactly in it: the gear on its pin)
        M[:3, 3], M[:3, :3], _ = snap_to_slot(c["task"], M[:3, 3], M[:3, :3], TrayPose(*(float(v) for v in tray)))
    qpos = np.concatenate([np.asarray(c["q"], float), [max(float(c["gap"]), 0.0)/2]*2, M[:3, 3], mat_to_quat(M[None, :3, :3])[0]])
    assert len(qpos) == NQ
    state = np.concatenate([[0.0], qpos, np.zeros(NV)])
    return state, tray


def live(c):
    """Rollouts of c["policy"] from the cell's state, on MMP with the training options: Grid's arguments."""
    from ..evaluate import TorchPolicy, env_config
    from ..real.preview import TRAIN_KW, rollout
    from ..sim.gpu.base import PART_P
    task, n = c["task"], int(c["episodes"])
    state, tray = cell_state(c)
    pick = task.endswith("-lift")
    if pick and tray is None:
        raise ValueError(f"{task} needs the movable tray's pose (the tracker has not seen it)")
    pol = TorchPolicy(c["policy"], [task], "cuda:0", deterministic=bool(c.get("deterministic")), obs_noise=1.0,
                      seed=int(c.get("seed", 0)), noise_profile="real_held")
    cfg = env_config(pol.args, 8)
    kw = dict(device="cuda:0", **TRAIN_KW)
    show = dict(label=f"live {os.path.basename(os.path.dirname(c['policy']))} | ")
    if pick:
        from ..sim.env import _tray_mocap
        from ..sim.scene import PhysicsConfig, build_xml
        cfg.movable_tray, cfg.kit_tray = True, False
        state = np.concatenate([state, tray])
        show.update(xml=build_xml(task, PhysicsConfig(movable_tray=True), visual=True),
                    mocap=np.repeat(_tray_mocap(tray[None])[:, None, :], n, 0), dist=1.0, elevation=-40.0)
    else:
        cfg.kit_tray = True
        kw["obstacles"] = False                              # (the real board: only the task's fixture)
        show.update(board_fixtures=False)
    say(status=f"simulating {n} episodes of {task} ...")
    t0 = time.monotonic()
    success, _, done_at, qpos, dt = rollout(pol, task, state, n, cfg, "mmp", kw, n)
    say(status=f"simulated in {time.monotonic()-t0:.0f} s; preparing the views ...")
    if pick:
        show["look"] = qpos[0, :, PART_P].mean(0)+[0.0, 0.0, 0.08]
    if c.get("board_meshes") and c.get("board_T") is not None:   # (the follower's own board meshes: the real cell's look)
        from ..real.perception import arm_to_sim
        from .zoom_grid import real_cell_xml
        show.update(xml=real_cell_xml(task, c["board_meshes"], arm_to_sim()@np.asarray(c["board_T"], float), tray), mocap=None,
                    board_fixtures=False)
        show.setdefault("look", qpos[0, :, PART_P].mean(0)+[0.0, 0.0, 0.08])
        show.update(dist=0.85, elevation=-32.0)
    return dict(task=task, qpos=qpos.astype(np.float32), success=success, done_at=done_at, dt=dt, **show)


def main():
    from multiprocessing import resource_tracker, shared_memory
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--max-w", type=int, default=1920)
    ap.add_argument("--max-h", type=int, default=1080)
    a = ap.parse_args()
    shm_c, shm_f = shared_memory.SharedMemory(a.ctrl), shared_memory.SharedMemory(a.frames)
    for s in (shm_c, shm_f):            # (the window owns them: not unlinked when this exits)
        try:
            resource_tracker.unregister(s._name, "shared_memory")
        except Exception:
            pass
    ctrl = np.ndarray((16,), np.float64, shm_c.buf)
    head = np.ndarray((HEADER,), np.float64, shm_f.buf)
    slots = [np.ndarray((a.max_h*a.max_w*3,), np.uint8, shm_f.buf, HEADER*8+i*a.max_h*a.max_w*3) for i in range(2)]
    commands = queue.Queue()

    def read():
        for line in sys.stdin:
            if line.strip():
                commands.put(line)
        commands.put('{"cmd": "quit"}')
    threading.Thread(target=read, daemon=True).start()
    grid, clock, paused_at, restart, frame_no, known = None, time.monotonic(), None, ctrl[8], 0, False
    warm_up()
    say(status="worker ready")
    while True:
        try:
            while True:
                c = json.loads(commands.get_nowait())
                if c["cmd"] == "quit":
                    return
                grid = None
                try:
                    if c["cmd"] == "replay":
                        from .zoom_grid import load_rollouts
                        say(status=f"loading {c['path']} ...")
                        r = load_rollouts(c["path"])
                    else:
                        r = live(c)
                    grid = Grid(**r)
                    clock, paused_at, known = time.monotonic(), None, False
                    say(**grid.info())
                except Exception as e:      # (one bad command does not end the worker)
                    import traceback
                    traceback.print_exc(file=sys.stderr)
                    say(error=f"{type(e).__name__}: {e}")
        except queue.Empty:
            pass
        if grid is None:
            time.sleep(0.05)
            continue
        t0 = time.monotonic()
        x, y, k, w, h, speed, paused = ctrl[1], ctrl[2], ctrl[3], int(ctrl[4]), int(ctrl[5]), ctrl[6], ctrl[7] > 0
        if ctrl[8] != restart:
            restart, clock = ctrl[8], t0
            paused_at = t0 if paused else None
        if paused and paused_at is None:
            paused_at = t0
        if not paused and paused_at is not None:
            clock += t0-paused_at;paused_at = None
        w, h = min(max(w, 16), a.max_w), min(max(h, 16), a.max_h)
        if k <= 0:
            time.sleep(0.02)
            continue
        t = ((paused_at or t0)-clock)*max(speed, 0.0)
        known = bool(known or t >= grid.loop)               # (after the first full pass: every outcome is shown)
        img, succeeded, ended, t = grid.frame(t, x, y, k, w, h, known)
        slot = 1-int(head[1]) if frame_no else 0
        slots[slot][:w*h*3] = img.reshape(-1).cpu().numpy()
        frame_no += 1
        head[2:8] = (w, h, t, succeeded, ended, known)
        head[1] = slot
        head[0] = frame_no
        grid.build_next()
        time.sleep(max(0.0, 1.0/FPS-(time.monotonic()-t0)))


if __name__ == "__main__":
    main()
