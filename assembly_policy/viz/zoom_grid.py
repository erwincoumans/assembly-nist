"""A zoom-out video over many episodes of one task: the central 2 x 2 episodes play their rollouts to the end; then
the view zooms out until the whole grid (every episode, one tile each, ceil(sqrt(N)) tiles a side) fills the frame,
holds, and zooms back in to the 2 x 2, while every episode replays its rollout in a loop. Each episode keeps its last
pose when it ends (until the loop restarts), its tile framed green (success) or red (failure, timeout).

Rendering: the MJWarp batch ray-tracer renders every world of a level in one pass; levels differ in tile resolution
and in how many of the central tiles they cover (LEVELS), and each frame uses the cheapest level whose tiles are at
least as fine as the screen's and that covers the view. The level's tiles are laid out as a mosaic on the GPU, then
cropped and scaled to the view.

zoom_video(task, qpos (T, N, nq), success, done_at, dt, out) is the entry point (real/preview.py --zoom-video).
"""
from __future__ import annotations

import math

import numpy as np

# (tile width, tile height, tiles a side covered): the levels, finest first
LEVELS = ((960, 540, 6), (384, 216, 16), (128, 72, 48), (64, 36, None))
GREEN, RED, GAP = (60, 200, 90), (220, 60, 50), (25, 27, 32)


def scene_xml(task, board_fixtures=True):
    """The task's scene for rendering (with the kitting trays); board_fixtures=False: without the other fixtures (their
    obstacles and visuals), a plain board as the real one."""
    import xml.etree.ElementTree as ET
    from ..sim.scene import PhysicsConfig, build_xml
    xml = build_xml(task, PhysicsConfig(kit_tray=True), visual=True)
    if board_fixtures:
        return xml
    root = ET.fromstring(xml)
    for parent in root.iter():
        for g in [c for c in parent if c.tag == "geom" and c.get("name", "").startswith(("obst_", "vis_obst_"))]:
            parent.remove(g)
    return ET.tostring(root, encoding="unicode")


def camera_frame(mjm, qpos0, task, look=None, dist=None, elevation=-35.0):
    """The view of viz/success_videos.py: between the part and its fixture, from the front left, 35 deg down (look,
    dist: another point and distance)."""
    import mujoco
    from ..sim.tasks import TASKS, scene_pose
    if look is None:
        d = mujoco.MjData(mjm)
        d.qpos[:len(qpos0)] = qpos0;mujoco.mj_forward(mjm, d)
        part = d.xpos[mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "part")].copy()
        fix = scene_pose(TASKS[task].fixture_scene)[0]
        look = 0.5*(part+fix)+[0.0, 0.0, 0.02]
        dist = float(np.clip(1.3*np.linalg.norm(part-fix)+0.3, 0.35, 0.95)) if dist is None else dist
    look = np.asarray(look, float)
    az, el = math.radians(150.0), math.radians(elevation)
    fwd = np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
    right = np.cross(fwd, [0.0, 0.0, 1.0]);right /= np.linalg.norm(right)
    return look-dist*fwd, np.concatenate([right, np.cross(right, fwd)])


def grid_order(side):
    """Grid cells (row, col) in episode order: square rings outward from the centre, so the central g x g block holds
    the first g*g episodes (g even)."""
    c = side/2
    cells = [(r, k) for r in range(side) for k in range(side)]
    ring = lambda rc: max(abs(rc[0]+.5-c), abs(rc[1]+.5-c))
    return sorted(cells, key=lambda rc: (ring(rc), math.atan2(rc[0]+.5-c, rc[1]+.5-c)))


def grid_index(order, side):
    """(side, side) torch tensor on the GPU: the episode of each grid cell."""
    import torch
    idx = np.empty((side, side), np.int64)
    for i, (r, c) in enumerate(order):
        idx[r, c] = i
    return torch.as_tensor(idx, device="cuda")


class Level:
    """MJWarp's batch ray-tracer over a g x g block of the grid (tiles W x H): render() of any block, its origin
    (r0, c0) (default: the central block, as lo)."""

    def __init__(self, mjm, cam, W, H, g, order, side, mocap=None):
        import mujoco_warp as mjw
        import torch
        self.W, self.H, self.g, self.side = W, H, g, side
        self.lo = (side-g)//2
        self.grid = grid_index(order, side)
        self.mocap = None if mocap is None else torch.as_tensor(mocap, dtype=torch.float32, device="cuda")
        self.m = mjw.put_model(mjm)
        self.d = mjw.make_data(mjm, nworld=g*g)
        self.rc = mjw.create_render_context(mjm, nworld=g*g, cam_res=(W, H), render_rgb=True, render_depth=False,
                                            cam_active=[cam], use_shadows=True, background_color=(0.33, 0.35, 0.40, 1.0))
        self.origin = None
        self.place(self.lo, self.lo)

    def reuse(self, mocap):
        """The same scene and grid size for other rollouts: their mocap poses (the render context stays)."""
        import torch
        self.mocap = None if mocap is None else torch.as_tensor(mocap, dtype=torch.float32, device="cuda")
        self.origin = None
        self.place(self.lo, self.lo)

    def place(self, r0, c0):
        """The level's worlds: the episodes of the g x g cells from (r0, c0), in mosaic order (row major)."""
        import warp as wp
        r0, c0 = int(min(max(r0, 0), self.side-self.g)), int(min(max(c0, 0), self.side-self.g))
        if (r0, c0) == self.origin:
            return
        self.origin = (r0, c0)
        self.episodes = self.grid[r0:r0+self.g, c0:c0+self.g].reshape(-1)
        if self.mocap is not None:     # (every episode's mocap bodies' poses (episodes, nmocap, 7: pos, quat wxyz), fixed)
            m = self.mocap[self.episodes]
            wp.copy(self.d.mocap_pos, wp.from_torch(m[..., :3].contiguous(), dtype=wp.vec3))
            wp.copy(self.d.mocap_quat, wp.from_torch(m[..., 3:].contiguous(), dtype=wp.quat))

    def render(self, qpos, ended, success, origin=None):
        """qpos (all episodes', torch on the GPU); origin: the block's first cell (row, column; default: the last one's);
        returns the mosaic (g H, g W, 3) uint8 on the GPU."""
        import mujoco_warp as mjw
        import torch
        import warp as wp
        if origin is not None:
            self.place(*origin)
        q = qpos[self.episodes]
        wp.copy(self.d.qpos, wp.from_torch(q.contiguous().float()))
        mjw.kinematics(self.m, self.d);mjw.camlight(self.m, self.d);mjw.refit_bvh(self.m, self.d, self.rc)
        mjw.render(self.m, self.d, self.rc)
        p = wp.to_torch(self.rc.rgb_data).to(torch.int32)
        img = torch.stack([(p >> 16) & 255, (p >> 8) & 255, p & 255], -1).to(torch.uint8).reshape(-1, self.H, self.W, 3)
        b = max(2, self.W//24)                                   # the outcome frame
        e, s = ended[self.episodes], success[self.episodes]
        col = torch.where(s[:, None], torch.tensor(GREEN, device=img.device), torch.tensor(RED, device=img.device)).to(torch.uint8)
        for sl in ((slice(None), slice(None, b)), (slice(None), slice(-b, None)), (slice(None, b), slice(None)), (slice(-b, None), slice(None))):
            v = img[:, sl[0], sl[1]]
            img[:, sl[0], sl[1]] = torch.where(e[:, None, None, None], col[:, None, None, :].expand_as(v), v)
        gap = max(1, self.W//96)                                  # the gaps between tiles
        gc = torch.tensor(GAP, dtype=torch.uint8, device=img.device)
        img[:, :gap] = gc;img[:, :, :gap] = gc
        g = self.g
        return img.reshape(g, g, self.H, self.W, 3).permute(0, 2, 1, 3, 4).reshape(g*self.H, g*self.W, 3)


def view(mosaic, level, side, k, out_w, out_h):
    """The view k tiles wide (and high), centred on the grid's centre, from a level's mosaic, as (out_h, out_w, 3)."""
    ky = k*(out_h/out_w)*(level.W/level.H)
    return view_at(mosaic, level, side/2-k/2, side/2-ky/2, k, out_w, out_h)


def view_at(mosaic, level, x, y, k, out_w, out_h):
    """The view k tiles wide whose top left corner is at (x, y) (in tiles of the whole grid: column, row), from a
    level's mosaic (its block's origin level.origin), as (out_h, out_w, 3) uint8 on the GPU; outside the grid: GAP."""
    import torch
    import torch.nn.functional as F
    W, H = level.W, level.H
    r0, c0 = level.origin
    x0 = (x-c0)*W;y0 = (y-r0)*H                                # the view in the mosaic's pixels
    s = out_w/(k*W)
    xa, ya = max(0, math.floor(x0)), max(0, math.floor(y0))
    xb, yb = min(mosaic.shape[1], math.ceil(x0+out_w/s)), min(mosaic.shape[0], math.ceil(y0+out_h/s))
    frame = torch.empty((3, out_h, out_w), device=mosaic.device)
    frame[:, :, :] = torch.tensor(GAP, device=mosaic.device)[:, None, None].float()
    if xb <= xa or yb <= ya:
        return frame.byte().permute(1, 2, 0)
    crop = mosaic[ya:yb, xa:xb].permute(2, 0, 1)[None].float()
    size = (max(1, round((yb-ya)*s)), max(1, round((xb-xa)*s)))
    big = F.interpolate(crop, size=size, mode="bilinear", antialias=s < 1, align_corners=False)[0]
    ox, oy = round((xa-x0)*s), round((ya-y0)*s)                # (where the crop lands in the frame)
    fx, fy = max(0, ox), max(0, oy)
    sx, sy = fx-ox, fy-oy
    w, h = min(out_w-fx, big.shape[2]-sx), min(out_h-fy, big.shape[1]-sy)
    if w > 0 and h > 0:
        frame[:, fy:fy+h, fx:fx+w] = big[:, sy:sy+h, sx:sx+w]
    return frame.clamp(0, 255).byte().permute(1, 2, 0)


def pick_level(levels, k, ky, out_w):
    """The level for a view k tiles wide, ky high: the coarsest whose tiles are at least 0.8 of the screen's and whose
    block covers the view (levels finest first)."""
    need = max(math.ceil(k), math.ceil(ky))+2
    cover = [L for L in levels if L.g >= min(L.side, need)]
    fine = [L for L in cover if L.W >= 0.8*out_w/k]
    return fine[-1] if fine else cover[0]


MODEL_CACHE = None      # (the compiled models' directory: $XDG_CACHE_HOME or ~/.cache, assembly_nist_zoom)


def model_key(task, qpos0, xml=None, look=None, dist=None, elevation=-35.0, board_fixtures=True, camera=None):
    """build_model's cache key: its arguments (the start pose only where the camera follows it) and the simulation code's
    and this file's modification times (a change rebuilds)."""
    import hashlib
    import os
    from pathlib import Path
    here = Path(__file__).resolve()
    code = max(f.stat().st_mtime for f in [here, *(here.parents[1]/"sim").glob("*.py")])
    look_key = None if look is None else np.round(np.asarray(look, float), 6).tolist()
    pose_key = np.round(np.asarray(qpos0, float), 6).tolist() if look is None else None
    cam_key = None if camera is None else np.round(np.asarray(camera, float), 6).tolist()
    if cam_key is not None:
        pose_key = None
    raw = repr((task, hashlib.sha1(xml.encode()).hexdigest() if xml else None, bool(board_fixtures), look_key, dist,
                float(elevation), pose_key, code, os.environ.get("ASSEMBLENIST_ROBOT"), os.environ.get("ASSEMBLENIST_LAYOUT"))
               + ((cam_key,) if cam_key is not None else ()))
    return hashlib.sha1(raw.encode()).hexdigest()


def build_model(task, qpos0, xml=None, look=None, dist=None, elevation=-35.0, board_fixtures=True, camera=None):
    """The scene's model with the zoom camera (the last one). The scene's XML takes seconds to make and compile, so the
    compiled model is kept on disk (MODEL_CACHE, model_key) and loaded from there next time. camera: an explicit view
    instead of look/dist/elevation, [pos (3), xyaxes (6), fovy (deg)] (MuJoCo's camera: x right, y up, looking along -z),
    e.g. a real camera's (static_camera())."""
    import os
    from pathlib import Path
    import mujoco
    cache = Path(MODEL_CACHE or Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))/"assembly_nist_zoom")
    path = cache/(model_key(task, qpos0, xml, look, dist, elevation, board_fixtures, camera)+".mjb")
    if path.exists():
        try:
            return mujoco.MjModel.from_binary_path(str(path))
        except Exception:
            pass
    xml = scene_xml(task, board_fixtures) if xml is None else xml
    spec = mujoco.MjSpec.from_string(xml)
    fovy = 45.0 if camera is None else float(camera[9])
    spec.worldbody.add_camera(name="zoom_view", pos=[0.0, 0.0, 1.0], fovy=fovy)
    mjm = spec.compile()                               # (once: the camera placed after, in the compiled model)
    if camera is None:
        pos, xyaxes = camera_frame(mjm, qpos0, task, look, dist, elevation)
    else:
        pos, xyaxes = np.asarray(camera[:3], float), np.asarray(camera[3:9], float)
    x, y = np.asarray(xyaxes[:3], float), np.asarray(xyaxes[3:], float)
    R = np.column_stack([x, y, np.cross(x, y)])
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    c = mjm.ncam-1
    mjm.cam_pos[c], mjm.cam_quat[c] = pos, q
    mjm.cam_pos0[c], mjm.cam_mat0[c] = pos, R.reshape(-1)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        mujoco.mj_saveModel(mjm, str(tmp), None)
        tmp.replace(path)
    except OSError:
        pass
    return mjm


def zoom_video(task, qpos, success, done_at, dt, out, out_w=1920, out_h=1080, fps=30, speed=0.5, hold_s=1.0,
               zoom_s=20.0, end_s=4.0, max_s=40.0, label="", done=0.995, board_fixtures=True, xml=None, mocap=None,
               look=None, dist=None, elevation=-35.0, camera=None):
    """qpos (T, N, nq): every episode's qpos at every control step (dt s); success, done_at (N,): its outcome and the
    step it ended at (-1: ran to T-1). speed: simulated seconds per video second. xml: the scene (default: scene_xml);
    mocap (N, nmocap, 7): every episode's mocap bodies' poses (pos, quat wxyz; e.g. the movable tray); look, dist,
    elevation: the camera (default: camera_frame's)."""
    import imageio.v2 as imageio
    import mujoco
    import torch
    from PIL import Image, ImageDraw, ImageFont
    T, N, nq = qpos.shape
    side = int(math.ceil(math.sqrt(N)));side += side % 2
    mjm = build_model(task, qpos[0, 0], xml, look, dist, elevation, board_fixtures, camera)
    assert mjm.nq == nq, (mjm.nq, nq)
    order = grid_order(side)
    # episodes beyond N (an incomplete grid) show episode 0 frozen at its start
    pad = side*side-N
    q_all = torch.as_tensor(np.concatenate([qpos, np.repeat(qpos[:, :1], pad, 1)], 1) if pad else qpos, dtype=torch.float32,
                            device="cuda")
    end = np.where(done_at >= 0, done_at+1, T-1)
    end = torch.as_tensor(np.concatenate([end, np.zeros(pad, int)]), device="cuda")
    succ = torch.as_tensor(np.concatenate([success, np.zeros(pad, bool)]), device="cuda")
    real = torch.as_tensor(np.arange(side*side) < N, device="cuda")
    if mocap is not None and pad:
        mocap = np.concatenate([mocap, np.repeat(mocap[:1], pad, 0)], 0)
    levels = [Level(mjm, mjm.ncam-1, W, H, min(g or side, side), order, side, mocap) for W, H, g in LEVELS]
    # (the video ends after done of the episodes have ended: a few timeouts would hold it to the horizon)
    sim_end = min(float(torch.quantile(end[:N].float(), done))*dt+1.0, float(end[:N].max())*dt, max_s*speed)
    # first the central 2 x 2 play the rollouts to the end (and hold hold_s); then the view zooms out over zoom_s while
    # every episode replays its rollout in a loop (all in step), stays zoomed out for end_s, zooms back in over zoom_s
    # and stays on the 2 x 2 for end_s
    loop_sim = sim_end+hold_s*speed                        # (a loop, in simulated seconds)
    t_zoom = loop_sim/speed                                # (the zoom's start, in video seconds)
    n_frames = int((t_zoom+2*zoom_s+2*end_s)*fps)+1
    n_succ_all = int(succ[:N].sum())
    k_end = float(side)
    font = ImageFont.load_default(size=28) if hasattr(ImageFont, "load_default") else None
    writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=8)
    try:
        for f in range(n_frames):
            tv = f/fps
            first = tv < t_zoom
            t_sim = min((tv*speed if first else ((tv-t_zoom)*speed) % loop_sim), sim_end)
            step = min(int(round(t_sim/dt)), T-1)
            z = min(max((tv-t_zoom)/zoom_s, 0.0), 1.0)-min(max((tv-t_zoom-zoom_s-end_s)/zoom_s, 0.0), 1.0)
            z = z*z*(3-2*z)                                        # eased
            k = math.exp(math.log(2.0)+z*(math.log(k_end)-math.log(2.0)))
            k_idx = torch.minimum(end, torch.tensor(step, device="cuda"))
            qnow = q_all[k_idx, torch.arange(side*side, device="cuda")]
            ended = ((end <= step) | (not first)) & real            # (the loops: every outcome framed)
            w_tile = out_w/k
            cover = [L for L in levels if L.g >= min(side, math.ceil(k)+2)]      # (finest first)
            fine = [L for L in cover if L.W >= 0.8*w_tile]
            lvl = fine[-1] if fine else cover[0]
            frame = view(lvl.render(qnow, ended, succ, (lvl.lo, lvl.lo)), lvl, side, k, out_w, out_h).cpu().numpy()
            img = Image.fromarray(frame);dr = ImageDraw.Draw(img)
            n_done, n_succ = int(ended.sum()), int((ended & succ).sum())
            if first:
                text = (f"{label}{task}: {N} episodes  |  t = {t_sim:4.1f} s  |  succeeded {n_succ}  failed {n_done-n_succ}  "
                        f"running {N-n_done}")
            else:      # (the loops: the outcome of every episode)
                text = (f"{label}{task}: {N} episodes  |  t = {t_sim:4.1f} s  |  succeeded {n_succ_all} of {N} "
                        f"({100.0*n_succ_all/N:.1f}%)")
            tw = dr.textlength(text, font=font)
            dr.rectangle([0, out_h-44, tw+24, out_h], fill=(15, 17, 22))
            dr.text((12, out_h-38), text, fill=(255, 255, 255), font=font)
            writer.append_data(np.asarray(img))
    finally:
        writer.close()
    return n_frames


def real_cell_xml(task, board_meshes, T_board, tray=None):
    """The scene in the real cell's look: the simulation's arm and part, the printed board's meshes (board_meshes: [(stl path, rgba)],
    in the follower's nominal world) moved by T_board (4x4: that world -> the simulation's), the printed movable tray at tray
    ([x, y, yaw, underside z], the simulation's world; None: none), the table at the real one's height (the board on 20 mm feet);
    without the simulation's board, fixtures and fixed kitting trays. Static: no tray mocap."""
    import tempfile
    import xml.etree.ElementTree as ET
    from pathlib import Path
    import trimesh
    root = ET.fromstring(scene_xml(task, False))
    wb, asset = root.find("worldbody"), root.find("asset")
    for g in list(wb.findall("geom")):
        if g.get("name") == "board" or (g.get("name") or "").startswith("tray_"):
            wb.remove(g)
        elif g.get("name") == "table":
            g.set("pos", "0 0 -0.020")
    for b in list(wb.findall("body")):
        if b.get("name") == "fixture":
            wb.remove(b)
    T = np.asarray(T_board, float)
    out = Path(tempfile.gettempdir())/"assembly_nist_real_cell"
    out.mkdir(exist_ok=True)
    key = hashlib_key(T)
    for k, (path, rgba) in enumerate(board_meshes):
        moved = out/f"{Path(path).stem}_{key}.stl"
        if not moved.exists():
            m = trimesh.load(path, process=False)
            trimesh.Trimesh(np.asarray(m.vertices)@T[:3, :3].T+T[:3, 3], m.faces, process=False).export(moved)
        ET.SubElement(asset, "mesh", name=f"real_board{k}", file=str(moved))
        ET.SubElement(wb, "geom", name=f"real_board{k}", type="mesh", mesh=f"real_board{k}", contype="0", conaffinity="0",
                      rgba=" ".join(f"{float(c):g}" for c in (*list(rgba)[:3], 1.0)))
    if tray is not None:
        x, y, yaw, z = (float(v) for v in tray)
        tray_dir = Path(__file__).resolve().parents[2]/"print/movable_tray"
        for name, rgba in (("movable_tray_body", "0.92 0.92 0.92 1"), ("movable_tray_inlay", "0.05 0.05 0.06 1")):
            ET.SubElement(asset, "mesh", name=name, file=str(tray_dir/f"{name}.obj"))
            ET.SubElement(wb, "geom", name=name, type="mesh", mesh=name, contype="0", conaffinity="0", rgba=rgba,
                          pos=f"{x} {y} {z}", euler=f"0 0 {yaw}")
    return ET.tostring(root, encoding="unicode")


def hashlib_key(T):
    import hashlib
    return hashlib.sha1(np.round(np.asarray(T, float), 6).tobytes()).hexdigest()[:10]


def static_camera(pose, K, width):
    """A real camera as build_model's camera: pose 4x4 camera -> the simulation's world (optical axes: x right, y down,
    z ahead), K its intrinsics for a picture `width` wide (the tiles keep the zoom view's 16:9; fovy from K's fy and the
    16:9 height)."""
    pose, K = np.asarray(pose, float), np.asarray(K, float)
    h = width*9/16
    fovy = math.degrees(2*math.atan(0.5*h/K[1, 1]))
    return np.concatenate([pose[:3, 3], pose[:3, 0], -pose[:3, 1], [fovy]])


def save_rollouts(path, task, qpos, success, done_at, dt, label="", xml=None, mocap=None, look=None, dist=None,
                  elevation=-35.0, board_fixtures=True, camera=None):
    """The rollouts and how to show them, for zoom_server.py's replay (the arguments of zoom_video; camera: build_model's)."""
    np.savez(path, task=task, qpos=np.asarray(qpos, np.float32), success=np.asarray(success, bool),
             done_at=np.asarray(done_at, np.int64), dt=float(dt), label=label, xml=xml or "",
             mocap=np.zeros(0) if mocap is None else np.asarray(mocap, np.float32),
             look=np.zeros(0) if look is None else np.asarray(look, float), dist=-1.0 if dist is None else float(dist),
             elevation=float(elevation), board_fixtures=bool(board_fixtures),
             camera=np.zeros(0) if camera is None else np.asarray(camera, float))


def load_rollouts(path):
    """save_rollouts' file as zoom_video's keyword arguments (with task, qpos, success, done_at, dt)."""
    f = np.load(path, allow_pickle=False)
    return dict(task=str(f["task"]), qpos=f["qpos"], success=f["success"], done_at=f["done_at"], dt=float(f["dt"]),
                label=str(f["label"]), xml=str(f["xml"]) or None, mocap=f["mocap"] if f["mocap"].size else None,
                look=f["look"] if f["look"].size else None, dist=None if float(f["dist"]) < 0 else float(f["dist"]),
                elevation=float(f["elevation"]), board_fixtures=bool(f["board_fixtures"]),
                camera=f["camera"] if "camera" in f.files and f["camera"].size else None)
