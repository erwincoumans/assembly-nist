"""A contact-point graph network world model of the gear and nut tasks, with model.py's interface: f(s, a, task) -> the
state after one 40 ms control step (model.TaskFrames' state and deltas, the same fit.py, backend.py, closed_loop.py).

The MLP of model.py sees the whole state as one vector, so contact at clearances of ~0.2 mm has to be read out of
coordinates normalized over the workspace (its geo2/geo3 features zoom them by hand). This network looks at the part
where it touches. Each part carries a dense set of candidate points on its collision surface (a gear: its convex
pieces; a nut: its convex hex body and its internal thread), and every step
  1. the candidates' signed distances (and normals) to the fixture, the board and the four finger pad boxes are
     evaluated: a nut's bolt is warp_sdf.bolt_sdf (the plugin's thread SDF, in torch); a gear's shaft and base plate
     are analytic, its two meshed neighbours a 2D distance grid of their teeth in their plane;
  2. the n_fix candidates nearest the fixture or the board and the n_grip nearest a finger pad become the graph's
     nodes, with their contact channels (distance at three scales and normal, per channel), their place on the part,
     their velocity and their slip relative to the hand;
  3. message passing: edges from each node's knn nearest nodes, and a hub node (the MLP's features: the robot's and
     the part's state, the action, the task) that every node talks to;
  4. the hub decodes the step's deltas, as the MLP's output does.
The selection (step 2) is not differentiated; the selected nodes' features are.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull

from ..sim.gears import SHAFT_CHAMFER, SHAFT_R, SHAFT_TOP
from ..sim.robot import quat_to_mat
from ..sim.tasks import BOARD_TOP_WORLD_Z, DATA_DIR, TASKS, scene_pose
from .model import DELTA_DIM, NA, D, S, Normalizer

TAN60 = math.sqrt(3.0)
FAMILIES = ("gear", "nut")
N_CH = 5                                  # contact channels: fixture A, fixture B, board, left pad, right pad
SCALES = (0.0002, 0.001, 0.005)           # tanh scales of the distances [m]
NODE_DIM = N_CH * (len(SCALES) + 3) + 3 + 3 + 3 + 3 + 3 + 2 + 2
EDGE_DIM = 7
GRID_HALF, GRID_N = 0.045, 2560          # a gear's neighbour grid: +-45 mm about its axis, 0.035 mm cells
FAR = 0.05                                # the distance of a channel that does not apply [m]
CACHE = DATA_DIR / "wm" / "gnn_geometry"


@dataclass
class GNNConfig:
    latent: int = 128
    rounds: int = 4
    n_fix: int = 48
    n_grip: int = 16
    knn: int = 4
    bf16: bool = True
    candidates: int = 2048


def gnn_config(a):
    n_fix, n_grip = (int(x) for x in a.nodes.split(","))
    return asdict(GNNConfig(latent=a.latent, rounds=a.rounds, n_fix=n_fix, n_grip=n_grip, knn=a.knn, bf16=bool(a.bf16)))


# ------------------------------------------------------------------------------------------------ signed distances
def _seg(r, s, ar, as_, br, bs):
    """Distance from (r, s) to the segment a-b, and the offset from its closest point (warp_sdf._seg)."""
    vr, vs = br - ar, bs - as_
    t = (((r - ar) * vr + (s - as_) * vs) / (vr * vr + vs * vs).clamp(min=1e-20)).clamp(0.0, 1.0)
    dr, ds = r - (ar + t * vr), s - (as_ + t * vs)
    return torch.sqrt(dr * dr + ds * ds + 1e-24), dr, ds


def thread2d(r, s, P, top, lo, hi, below):
    """warp_sdf._thread2d with tensor parameters: the signed distance to the periodic trapezoid profile and its
    (r, s) gradient; material where r < profile (below) or r > profile."""
    s1 = 0.5 * P - (top - hi) / TAN60
    s0 = (0.5 * P - (top - lo) / TAN60).clamp(min=0.0)
    s1 = torch.maximum(s1, s0)
    s2, s3 = P - s1, P - s0
    segs = [(hi, s2 - P, lo, s3 - P), (lo, s3 - P, lo, s0), (lo, s0, hi, s1), (hi, s1, hi, s2), (hi, s2, lo, s3),
            (lo, s3, lo, P + s0), (lo, P + s0, hi, P + s1)]
    out = [_seg(r, s, *g) for g in segs]
    dist = torch.stack([o[0] for o in out], -1)
    k = dist.argmin(-1, keepdim=True)
    best = dist.gather(-1, k)[..., 0]
    dr = torch.stack([o[1] for o in out], -1).gather(-1, k)[..., 0]
    ds = torch.stack([o[2] for o in out], -1).gather(-1, k)[..., 0]
    rs = torch.minimum(torch.maximum(top - TAN60 * (s - 0.5 * P).abs(), lo), hi)
    inside = (r < rs) if below else (r > rs)
    sgn = torch.where(inside, -1.0, 1.0)
    return sgn * best, sgn * dr / best, sgn * ds / best


def helix(p, P, phase):
    """Cylinder radius and the helix coordinate s in [0, P) of points p (..., 3) about z."""
    x, y, z = p.unbind(-1)
    r = torch.sqrt(x * x + y * y + 1e-24)
    u = z / P - torch.atan2(y, x) / (2 * math.pi) + phase
    return r, P * (u - torch.floor(u))


def thread_normal(p, r, P, gr, gs):
    """warp_sdf._thread_grad: the profile's (r, s) gradient to xyz, normalized."""
    x, y, _ = p.unbind(-1)
    k = -P / (2 * math.pi) / (r * r).clamp(min=1e-18)
    g = torch.stack([gr * x / r + gs * (-k * y), gr * y / r + gs * (k * x), gs], -1)
    return g / g.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def bolt_sdf(p, A):
    """warp_sdf.bolt_sdf: distance (...) and normal (..., 3) of the externally threaded shank. A: (..., 7) per point
    [pitch, rp, root, crest, thread_z0, thread_z1, phase]."""
    P, rp, root, crest, z0, z1, ph = A.unbind(-1)
    r, s = helix(p, P, ph)
    d, gr, gs = thread2d(r, s, P, rp + 0.25 * P * TAN60, root, crest, True)
    n = thread_normal(p, r, P, gr, gs)
    z = p[..., 2]
    h = math.sqrt(0.5)
    ux, uy = p[..., 0] / r, p[..., 1] / r
    zero, one = torch.zeros_like(z), torch.ones_like(z)
    cands = torch.stack([d, z0 - z, z - z1, (z - z1 + (r - root)) * h], -1)
    normals = torch.stack([n, torch.stack([zero, zero, -one], -1), torch.stack([zero, zero, one], -1),
                           torch.stack([h * ux, h * uy, h * one], -1)], -2)
    k = cands.argmax(-1, keepdim=True)
    return cands.gather(-1, k)[..., 0], normals.gather(-2, k[..., None].expand(*k.shape[:-1], 1, 3))[..., 0, :]


def box_sdf(p, half):
    """Distance and outward normal of points p (..., 3) in a box's frame (half extents (3,) or (..., 3))."""
    q = p.abs() - half
    qo = q.clamp(min=0.0)
    out = torch.sqrt((qo * qo).sum(-1) + 1e-24)
    d = out + q.amax(-1).clamp(max=0.0)
    sgn = torch.where(p < 0, -1.0, 1.0)
    n_in = torch.nn.functional.one_hot(q.argmax(-1), 3).to(p.dtype)
    n = torch.where((out > 1e-9)[..., None], qo / out.clamp(min=1e-12)[..., None], n_in) * sgn
    return d, n


def nut_thread_points(nut, n, rng):
    """n points on a nut's internal thread (warp_sdf.nut_sdf's profile) and their normals (into the hole)."""
    P, rp, c, minor, major, z0, z1, ph = (nut[k] for k in ("pitch", "rp", "clearance", "minor", "major", "z0", "z1",
                                                         "phase"))
    top = rp + c + 0.25 * P * TAN60
    th, z = rng.random(n) * 2 * math.pi, z0 + rng.random(n) * (z1 - z0)
    u = z / P - th / (2 * math.pi) + ph
    s = P * (u - np.floor(u))
    r = np.clip(top - TAN60 * np.abs(s - 0.5 * P), minor, major)
    pts = np.c_[r * np.cos(th), r * np.sin(th), z]
    # normals: the profile's gradient just off the surface, in the hole (free space)
    f = lambda x: torch.as_tensor(np.asarray(x, np.float64))
    q = f(np.c_[(r - 5e-5) * np.cos(th), (r - 5e-5) * np.sin(th), z])
    rr, ss = helix(q, f(P), f(ph))
    _, gr, gs = thread2d(rr, ss, f(P), f(top), f(minor), f(major), False)
    return pts, thread_normal(q, rr, f(P), gr, gs).numpy()


def hull_points(V, n, rng):
    """n area-weighted points on the convex hull of V, their outward normals, and the hull's plane equations."""
    h = ConvexHull(V)
    tri = V[h.simplices]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    f = rng.choice(len(tri), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = tri[f, 0] + u[:, None] * (tri[f, 1] - tri[f, 0]) + v[:, None] * (tri[f, 2] - tri[f, 0])
    return pts, h.equations[f, :3], h.equations, area.sum()


def fps(x, k, seed=0):
    """Farthest point sampling: indices of k of the points x (n, 3)."""
    rng = np.random.default_rng(seed)
    idx = np.empty(k, np.int64)
    d = np.full(len(x), np.inf)
    i = int(rng.integers(len(x)))
    for j in range(k):
        idx[j] = i
        d = np.minimum(d, ((x - x[i]) ** 2).sum(1))
        i = int(d.argmax())
    return idx


def gear_candidates(asset, n, rng, dense=40000):
    """Points on a gear's collision surface (its convex pieces, sim/gears.py; faces shared by pieces left out)."""
    from ..sim.gears import gear_convex_pieces
    pieces = gear_convex_pieces(asset)
    areas = [ConvexHull(V).area for V in pieces]
    counts = np.maximum((np.asarray(areas) / sum(areas) * dense).astype(int), 4)
    pts, nrm, eqs = [], [], []
    for V, c in zip(pieces, counts):
        p, nr, eq, _ = hull_points(V, c, rng)
        pts.append(p); nrm.append(nr); eqs.append(eq)
    owner = np.concatenate([np.full(len(p), i) for i, p in enumerate(pts)])
    pts, nrm = np.concatenate(pts), np.concatenate(nrm)
    buried = np.zeros(len(pts), bool)
    for i, eq in enumerate(eqs):
        inside = ((pts @ eq[:, :3].T + eq[:, 3]) < -2e-5).all(1) & (owner != i)
        buried |= inside
    pts, nrm = pts[~buried], nrm[~buried]
    keep = fps(pts, n)
    return pts[keep], nrm[keep]


def nut_candidates(task, n, rng, thread_share=0.7):
    """Points on a nut's internal thread and on its convex hex body (scene.part_geoms)."""
    from ..sim.scene import hull_vertices
    from ..sim.threads import thread_attributes
    _, nut = thread_attributes(task.name)
    tp, tn = nut_thread_points(nut, 30000, rng)
    hp, hn, _, _ = hull_points(hull_vertices(task.part_asset), 20000, rng)
    # (the hull caps the hole: its points over the hole are not surface)
    r_hole = nut["major"] + 2e-4
    over_hole = np.hypot(hp[:, 0], hp[:, 1]) < r_hole
    hp, hn = hp[~over_hole], hn[~over_hole]
    k_t = int(n * thread_share)
    it, ih = fps(tp, k_t), fps(hp, n - k_t)
    return np.concatenate([tp[it], hp[ih]]), np.concatenate([tn[it], hn[ih]])


def neighbour_grid(task, device):
    """A gear's two meshed neighbours (scene.fixture_geoms) as a 2D signed-distance grid in the fixture's xy plane,
    centred on the gear's shaft: (3, N, N) [distance, gradient x, gradient y], the grid's origin, its cell, and the z
    slab of the neighbours' teeth and webs."""
    from ..sim.gears import FACE_Z, GEARS, gear_convex_pieces
    fpos, fquat = scene_pose(task.fixture_scene)
    Rf = quat_to_mat(fquat)
    polys, zs = [], []
    for other in GEARS:
        if other == task.part_asset:
            continue
        gpos, gquat = scene_pose(other)
        R, t = Rf.T @ quat_to_mat(gquat), Rf.T @ (gpos - fpos)
        for piece in gear_convex_pieces(other):
            V = piece @ R.T + t
            if V[:, 2].max() > FACE_Z[1] + t[2] + 1e-4:           # (its hub: above the teeth of the moving gear)
                continue
            polys.append(V[ConvexHull(V[:, :2]).vertices, :2])
            zs.append(V[:, 2])
    zs = np.concatenate(zs)
    cx = GEARS[task.part_asset][0]
    h = 2 * GRID_HALF / (GRID_N - 1)
    x0, y0 = cx - GRID_HALF, -GRID_HALF
    dev = device if torch.cuda.is_available() else "cpu"
    ax = torch.arange(GRID_N, device=dev, dtype=torch.float64) * h
    X, Y = torch.meshgrid(x0 + ax, y0 + ax, indexing="xy")            # (rows y, columns x)
    inside = torch.zeros_like(X, dtype=torch.bool)
    for poly in polys:
        Pt = torch.as_tensor(poly, device=dev)
        if Pt[:, 0].max() < x0 or Pt[:, 0].min() > x0 + 2 * GRID_HALF or Pt[:, 1].max() < y0 or Pt[:, 1].min() > -y0:
            continue
        a, b = Pt, torch.roll(Pt, -1, 0)                              # (ConvexHull: counter-clockwise)
        ok = torch.ones_like(inside)
        for (ax_, ay_), (bx_, by_) in zip(a.tolist(), b.tolist()):
            ok &= (bx_ - ax_) * (Y - ay_) - (by_ - ay_) * (X - ax_) >= 0
        inside |= ok
    m = inside.cpu().numpy()
    d_out, d_in = distance_transform_edt(~m), distance_transform_edt(m)
    sdf = np.where(m, -(d_in - 0.5), d_out - 0.5) * h
    gy, gx = np.gradient(sdf, h)
    g = np.hypot(gx, gy).clip(min=1e-9)
    return np.stack([sdf, gx / g, gy / g]).astype(np.float32), (x0, y0), h, (float(zs.min()), float(zs.max()))


# ------------------------------------------------------------------------------------------------ geometry tables
class ContactGeometry:
    """Per task: candidate points (and normals) in the part frame, the goal-to-fixture transform and the fixture's
    distance parameters; per robot: the finger pad boxes. Built once (cached in DATA_DIR/wm/gnn_geometry)."""

    def __init__(self, frames, n_cand, mjm, device):
        self.frames, self.dev = frames, device
        tasks = frames.task_names
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        cand, cnrm, fam, Rgf, tgf, bolt, shaft, slab, grids, gorg = [], [], [], [], [], [], [], [], [], []
        CACHE.mkdir(parents=True, exist_ok=True)
        for k, name in enumerate(tasks):
            task = TASKS[name]
            if task.family not in FAMILIES:
                raise NotImplementedError(f"the GNN world model covers gears and nuts, not {name} ({task.family})")
            path = CACHE / f"{name}_{n_cand}.npz"
            if path.exists():
                z = np.load(path)
                pts, nrm = z["pts"], z["nrm"]
                grid = z["grid"] if "grid" in z else None
                meta = z["meta"] if "meta" in z else None
            else:
                rng = np.random.default_rng(k)
                grid = meta = None
                if task.family == "gear":
                    pts, nrm = gear_candidates(task.part_asset, n_cand, rng)
                    grid, (x0, y0), h, (zlo, zhi) = neighbour_grid(task, device)
                    meta = np.array([x0, y0, h, zlo, zhi])
                    np.savez(path, pts=pts, nrm=nrm, grid=grid, meta=meta)
                else:
                    pts, nrm = nut_candidates(task, n_cand, rng)
                    np.savez(path, pts=pts, nrm=nrm)
            cand.append(pts); cnrm.append(nrm)
            fam.append(FAMILIES.index(task.family))
            fpos, fquat = scene_pose(task.fixture_scene)
            Rf = quat_to_mat(fquat)
            G, gp = frames.goal_R[k].cpu().numpy(), frames.goal_p[k].cpu().numpy()
            Rgf.append(Rf.T @ G); tgf.append(Rf.T @ (gp - fpos))
            if task.family == "nut":
                from ..sim.threads import thread_attributes
                b, _ = thread_attributes(name)
                bolt.append([b["pitch"], b["rp"], b["root"], b["crest"], b["thread_z0"], b["thread_z1"], b["phase"]])
                shaft.append([0.0, 0.0]); slab.append([0.0, 0.0]); gorg.append([0.0, 0.0, 1.0])
            else:
                from ..sim.gears import GEARS
                bolt.append([0.00175, 0.005, 0.0045, 0.006, 0.0, 0.0, 0.0])        # (unused: a gear)
                shaft.append([GEARS[task.part_asset][0], 0.0])
                slab.append([float(meta[3]), float(meta[4])])
                gorg.append([float(meta[0]), float(meta[1]), float(meta[2])])
            grids.append(grid)
        self.cand, self.cnrm = f(np.stack(cand)), f(np.stack(cnrm))                 # (T, M, 3)
        self.family = torch.as_tensor(fam, device=device)
        self.Rgf, self.tgf = f(np.stack(Rgf)), f(np.stack(tgf))
        self.bolt, self.shaft, self.slab, self.gorg = f(bolt), f(shaft), f(slab), f(gorg)
        # the gears' grids side by side (an atlas: one grid_sample for every environment)
        self.tile = torch.as_tensor([sum(g is not None for g in grids[:k]) for k in range(len(grids))], device=device)
        gs = [g for g in grids if g is not None]
        self.n_tiles = max(len(gs), 1)
        self.atlas = (f(np.concatenate(gs, axis=2))[None] if gs else torch.zeros(1, 3, 2, 2, device=device))
        # the finger pads: the box geoms of the two finger bodies, in the hand frame at finger joint 0, with the
        # joints' axes (slide)
        pads = []
        for i, fb in enumerate(("left_finger", "right_finger")):
            b = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, fb)
            Rb = quat_to_mat(mjm.body_quat[b])
            axis = Rb @ mjm.jnt_axis[mjm.body_jntadr[b]]
            for g in range(mjm.ngeom):
                if mjm.geom_bodyid[g] == b and mjm.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                    pads.append((i, mjm.body_pos[b] + Rb @ mjm.geom_pos[g], axis, Rb @ quat_to_mat(mjm.geom_quat[g]),
                                 mjm.geom_size[g].copy()))
        assert pads, "no finger pad boxes"
        self.pad_finger = torch.as_tensor([p[0] for p in pads], device=device)
        self.pad_sel = [[j for j, p in enumerate(pads) if p[0] == i] for i in range(2)]
        self.pad_c0, self.pad_axis = f([p[1] for p in pads]), f([p[2] for p in pads])
        self.pad_R, self.pad_half = f([p[3] for p in pads]), f([p[4] for p in pads])

    # ---------------------------------------------------------------- per-step context
    def context(self, s, task):
        """The hand (pose and the TCP's twist) and the pads, in the goal frame, of states s (B, STATE_DIM)."""
        fr = self.frames
        G, gp = fr.goal_R[task], fr.goal_p[task]
        Gt = G.transpose(-1, -2)
        fk = fr.fk.forward(s[:, S["q"]])
        Rh = Gt @ fk["tcp_R"]
        tcp = (Gt @ (fk["tcp_p"] - gp)[..., None])[..., 0]
        ph = tcp - (Rh @ fr.fk.tcp_pos[:, None])[..., 0]
        lin_w, ang_w = fr.fk.tcp_twist(fk, s[:, S["qd"]])
        lin, ang = (Gt @ lin_w[..., None])[..., 0], (Gt @ ang_w[..., None])[..., 0]
        q_f = s[:, S["f"]][:, self.pad_finger]                                      # (B, pads)
        c = self.pad_c0 + self.pad_axis * q_f[..., None]                            # (B, pads, 3) hand frame
        pad_p = ph[:, None] + (Rh[:, None] @ c[..., None])[..., 0]                  # goal frame
        pad_R = Rh[:, None] @ self.pad_R                                            # (B, pads, 3, 3)
        return dict(G=G, gp=gp, tcp=tcp, lin=lin, ang=ang, pad_p=pad_p, pad_R=pad_R)

    # ---------------------------------------------------------------- channels
    def fixture(self, x, task):
        """Channels A and B of the fixture for goal-frame points x (B, M, 3): a nut's A is its bolt (B absent); a
        gear's A its neighbours' teeth, B its shaft and the base plate. Each: distance (B, M), normal (B, M, 3) in the
        goal frame."""
        B, M, _ = x.shape
        Rgf = self.Rgf[task]
        xf = (x @ Rgf.transpose(-1, -2)) + self.tgf[task][:, None]                  # fixture frame
        to_goal = lambda n: n @ Rgf                                                  # (rows: R^T n)
        nut = (self.family[task] == 1)[:, None]
        # nuts: the bolt
        db, nb = bolt_sdf(xf, self.bolt[task][:, None].expand(B, M, 7))
        # gears: the neighbours (grid, z slab)
        org = self.gorg[task]                                                        # (B, 3): x0, y0, h
        span = (GRID_N - 1) * org[:, 2:3]
        col = ((xf[..., 0] - org[:, 0:1]) / span).clamp(0, 1) * (GRID_N - 1) + self.tile[task][:, None] * GRID_N
        row = ((xf[..., 1] - org[:, 1:2]) / span).clamp(0, 1) * (GRID_N - 1)
        W = GRID_N * self.n_tiles
        uv = torch.stack([col / max(W - 1, 1) * 2 - 1, row / (GRID_N - 1) * 2 - 1], -1)
        smp = torch.nn.functional.grid_sample(self.atlas, uv.reshape(1, B * M, 1, 2), align_corners=True,
                                              padding_mode="border").reshape(3, B, M)
        lo, hi = self.slab[task][:, 0:1], self.slab[task][:, 1:2]
        dz = (xf[..., 2] - 0.5 * (lo + hi)).abs() - 0.5 * (hi - lo)
        zero = torch.zeros_like(dz)
        n2 = torch.stack([smp[1], smp[2], zero], -1)
        nz = torch.stack([zero, zero, torch.sign(xf[..., 2] - 0.5 * (lo + hi))], -1)
        dn = torch.maximum(smp[0], dz)
        nn_ = torch.where((smp[0] >= dz)[..., None], n2, nz)
        # gears: the shaft (chamfered cylinder from the plate up) and the base plate (gears.gear_base_geoms)
        rel = xf[..., :2] - self.shaft[task][:, None]
        r = torch.sqrt((rel ** 2).sum(-1) + 1e-24)
        ur = rel / r[..., None]
        h = math.sqrt(0.5)
        cand = torch.stack([r - SHAFT_R, xf[..., 2] - SHAFT_TOP, ((r - SHAFT_R) + (xf[..., 2] - SHAFT_TOP) + SHAFT_CHAMFER) * h], -1)
        cn = torch.stack([torch.cat([ur, zero[..., None]], -1), torch.stack([zero, zero, zero + 1], -1),
                          torch.cat([ur * h, zero[..., None] + h], -1)], -2)
        k = cand.argmax(-1, keepdim=True)
        ds = cand.gather(-1, k)[..., 0]
        ns = cn.gather(-2, k[..., None].expand(B, M, 1, 3))[..., 0, :]
        dp, np_ = box_sdf(xf - xf.new_tensor([0.0, 0.0, 0.0025]), xf.new_tensor([0.075, 0.0375, 0.0025]))
        use_s = ds < dp
        dsb = torch.where(use_s, ds, dp)
        nsb = torch.where(use_s[..., None], ns, np_)
        dA = torch.where(nut, db, dn)
        nA = torch.where(nut[..., None], nb, nn_)
        dB = torch.where(nut, torch.full_like(dsb, FAR), dsb)
        nB = torch.where(nut[..., None], torch.zeros_like(nsb), nsb)
        return (dA, to_goal(nA)), (dB, to_goal(nB))

    def board(self, x, ctx):
        G, gp = ctx["G"], ctx["gp"]
        z = (x @ G[:, 2:3].transpose(-1, -2))[..., 0] + gp[:, 2:3]                 # (world z: row 2 of G)
        return z - BOARD_TOP_WORLD_Z, G[:, 2][:, None].expand_as(x)

    def pads(self, x, ctx):
        """Per finger (left, right): the nearer of its pad boxes, distance (B, M) and normal (B, M, 3)."""
        rel = x[:, None] - ctx["pad_p"][:, :, None]                                  # (B, pads, M, 3)
        local = rel @ ctx["pad_R"]                                                   # (R^T rel)
        d, n = box_sdf(local, self.pad_half[None, :, None])
        n = n @ ctx["pad_R"].transpose(-1, -2)
        out = []
        for sel in self.pad_sel:
            di, ni = d[:, sel], n[:, sel]
            k = di.argmin(1, keepdim=True)
            out.append((di.gather(1, k)[:, 0], ni.gather(1, k[..., None].expand(-1, -1, -1, 3))[:, 0]))
        return out

    def channels(self, x, task, ctx):
        (dA, nA), (dB, nB) = self.fixture(x, task)
        db, nb = self.board(x, ctx)
        (dl, nl), (dr, nr) = self.pads(x, ctx)
        return [(dA, nA), (dB, nB), (db, nb), (dl, nl), (dr, nr)]

    # ---------------------------------------------------------------- the graph
    def graph(self, s, task, n_fix, n_grip, knn):
        """Node features (B, K, NODE_DIM), neighbours (B, K, knn) and edge features (B, K, knn, EDGE_DIM)."""
        B = s.shape[0]
        R = s[:, S["R"]].reshape(B, 3, 3)
        p = s[:, S["p"]]
        ctx = self.context(s, task)
        with torch.no_grad():
            C = self.cand[task]
            xa = p[:, None] + C @ R.transpose(-1, -2)
            ch = self.channels(xa, task, ctx)
            d_fix = torch.minimum(torch.minimum(ch[0][0], ch[1][0]), ch[2][0])
            d_grip = torch.minimum(ch[3][0], ch[4][0])
            idx = torch.cat([(-d_fix).topk(n_fix, 1).indices, (-d_grip).topk(n_grip, 1).indices], 1)   # (B, K)
        K = idx.shape[1]
        g3 = idx[..., None].expand(B, K, 3)
        xp = self.cand[task].gather(1, g3)
        npart = self.cnrm[task].gather(1, g3)
        x = p[:, None] + xp @ R.transpose(-1, -2)
        n_goal = npart @ R.transpose(-1, -2)
        feats = []
        for d, n in self.channels(x, task, ctx):
            feats += [torch.tanh(d[..., None] / sc) for sc in SCALES] + [n]
        w, v = s[:, S["w"]], s[:, S["v"]]
        v_pt = v[:, None] + torch.cross(w[:, None].expand_as(x), x - p[:, None], dim=-1)
        v_hand = ctx["lin"][:, None] + torch.cross(ctx["ang"][:, None].expand_as(x), x - ctx["tcp"][:, None], dim=-1)
        kind = torch.zeros(B, K, 2, device=s.device)
        kind[:, :n_fix, 0] = 1
        kind[:, n_fix:, 1] = 1
        fam = torch.nn.functional.one_hot(self.family[task], 2).float()[:, None].expand(B, K, 2)
        nodes = torch.cat(feats + [xp / 0.02, n_goal, x / 0.05, v_pt, v_pt - v_hand, kind, fam], -1)
        # edges: each node's knn nearest nodes (goal frame)
        with torch.no_grad():
            dist = torch.cdist(x, x)
            dist = dist + torch.eye(K, device=s.device) * 1e3
            nbr = dist.topk(knn, -1, largest=False).indices                        # (B, K, knn)
        gk = nbr.reshape(B, K * knn)[..., None].expand(B, K * knn, 3)
        xj = x.gather(1, gk).reshape(B, K, knn, 3)
        pj = xp.gather(1, gk).reshape(B, K, knn, 3)
        rel = (xj - x[:, :, None]) / 0.005
        edges = torch.cat([rel, torch.sqrt((rel * rel).sum(-1, keepdim=True) + 1e-12), (pj - xp[:, :, None]) / 0.005], -1)
        return nodes, nbr, edges


# ------------------------------------------------------------------------------------------------ the network
def mlp(i, o, h, ln=True, depth=2):
    layers = [nn.Linear(i, h), nn.SiLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(h, h), nn.SiLU()]
    layers.append(nn.Linear(h, o))
    if ln:
        layers.append(nn.LayerNorm(o))
    return nn.Sequential(*layers)


class GNNWorldModel(nn.Module):
    """f(s, a, task) -> next state, as model.WorldModel, from a contact-point graph (module docstring)."""

    def __init__(self, frames, hub_dim, cfg: dict, prior=False, mjm=None):
        super().__init__()
        from ..sim.scene import build_xml
        self.frames, self.cfg, self.use_prior = frames, dict(cfg), prior
        mjm = mjm if mjm is not None else mujoco.MjModel.from_xml_string(build_xml(frames.task_names[0]))
        self.geo = ContactGeometry(frames, cfg["candidates"], mjm, frames.device)
        L, R = cfg["latent"], cfg["rounds"]
        self.hub_in, self.node_in, self.out = Normalizer(hub_dim), Normalizer(NODE_DIM), Normalizer(DELTA_DIM)
        self.enc_hub, self.enc_node, self.enc_edge = mlp(hub_dim, L, L), mlp(NODE_DIM, L, L), mlp(EDGE_DIM, L, L)
        self.edge = nn.ModuleList(mlp(3 * L, L, L, depth=1) for _ in range(R))
        self.node = nn.ModuleList(mlp(3 * L, L, L, depth=1) for _ in range(R))
        self.hub = nn.ModuleList(mlp(3 * L, L, L, depth=1) for _ in range(R))
        self.dec = nn.Sequential(nn.Linear(L, L), nn.SiLU(), nn.Linear(L, L), nn.SiLU(), nn.Linear(L, DELTA_DIM))
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)

    def prior(self, s):
        d = torch.zeros(s.shape[:-1] + (DELTA_DIM,), device=s.device, dtype=s.dtype)
        if self.use_prior:
            h = self.frames.dt
            for pos, vel in (("q", "qd"), ("f", "fd"), ("p", "v"), ("rot", "w")):
                d[..., D[pos]] = h * s[..., S[vel]]
        return d

    def inputs(self, s, a, task, engine=None):
        c = self.cfg
        hub = self.frames.features(s, a, task, engine)
        nodes, nbr, edges = self.geo.graph(s, task, c["n_fix"], c["n_grip"], c["knn"])
        return hub, nodes, nbr, edges

    @torch.no_grad()
    def fit_normalizers(self, s, act, tk, en, n=16384, chunk=2048):
        """From one-step windows (fit.py): the hub's and the nodes' input statistics (from n of them, in chunks) and
        the deltas' (from all)."""
        hubs, nodes = [], []
        for i in range(0, min(n, s.shape[1]), chunk):
            j = slice(i, min(i + chunk, n, s.shape[1]))
            h, nd, _, _ = self.inputs(s[0][j], act[0][j], tk[j], None if en is None else en[j])
            hubs.append(h); nodes.append(nd)
        self.hub_in.fit(torch.cat(hubs))
        self.node_in.fit(torch.cat(nodes))
        self.out.fit(self.frames.delta(s[0], s[1]) - self.prior(s[0]))

    def forward(self, s, a, task, engine=None):
        hub, nodes, nbr, edges = self.inputs(s, a, task, engine)
        _, g = self.frames.act(s, a)
        B, K, k = nbr.shape
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(self.cfg["bf16"]) and s.is_cuda):
            u = self.enc_hub((hub - self.hub_in.mean) / self.hub_in.std)
            h = self.enc_node((nodes - self.node_in.mean) / self.node_in.std)
            e = self.enc_edge(edges)
            gi = nbr.reshape(B, K * k)
            for r in range(self.cfg["rounds"]):
                L = h.shape[-1]
                hj = h.gather(1, gi[..., None].expand(B, K * k, L)).reshape(B, K, k, L)
                hi = h[:, :, None].expand(B, K, k, L)
                e = e + self.edge[r](torch.cat([e, hi, hj], -1))
                h = h + self.node[r](torch.cat([h, e.sum(2), u[:, None].expand(B, K, L)], -1))
                u = u + self.hub[r](torch.cat([u, h.mean(1), h.amax(1)], -1))
            out = self.dec(u)
        d = out.float() * self.out.std + self.out.mean + self.prior(s)
        return self.frames.integrate(s, d, g)

    def rollout(self, s0, actions, task, engine=None):
        out = [s0]
        for a in actions:
            out.append(self(out[-1], a, task, engine))
        return torch.stack(out)
