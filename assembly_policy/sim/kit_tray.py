"""Kitting trays for the Piper's real board: where the rods, pegs and gears wait to be picked, beside the board.

Two trays, one on each side of the board in the band the Piper reaches pointing down (25 to 35 cm from its base):
  - pegs: the four round and the four rectangular pegs upright in square pockets POCKET_DEPTH deep (a rectangle's long
    side along the tray), a finger's width apart along the tray and a finger and a stroke across it, so the open
    gripper comes down around one peg's top without touching its neighbours
  - gears: the three gears flat on pins as the board's gear shafts (9.5 mm in their 10 mm bores, PIN_HEIGHT tall), a
    finger's thickness and a margin between their rims
Each tray has two ArUco markers (DICT_4X4_50, as the board's: ids 4, 5 and 6, 7) at its ends, so a camera finds its
pose; a part waiting in its slot is then where slot_pose says, relative to its tray's markers.

A tray's frame: the centre of its top, x along its length (the markers' x), z up. Its top is TOP_Z in the simulation's
world (the board's top + 15 mm: the real tray stands TOP_Z + 20 mm tall on the table, as the board on its 20 mm feet).
tools/build_kit_tray.py makes the printable trays from this layout; scene.py adds them to a task's scene (as boxes and
cylinders) with PhysicsConfig.kit_tray.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .robot import axis_angle_quat, quat_to_mat
from .tasks import TASKS

TOP_Z = 0.024                   # world z of the trays' tops (the pockets' floors at the board's top, 0.009)
POCKET_DEPTH = 0.015
POCKET_CLEARANCE = 0.0003       # per side, around a peg (+ the print's compensation)
PIN_R, PIN_HEIGHT = 0.00475, 0.008
MARKER_SIZE = 0.030             # a marker's black square (one white cell around it: 40 mm)
FLOOR_Z = TOP_Z - POCKET_DEPTH
# the pegs' cross-sections (half-widths x, y; a rectangle's long side along x), as resets.PRISM
PEG_HALF = {"R4": (0.002, 0.002), "R8": (0.004, 0.004), "R12": (0.006, 0.006), "R16": (0.008, 0.008),
            "P4": (0.002, 0.002), "P8": (0.004, 0.0035), "P12": (0.006, 0.004), "P16": (0.008, 0.005)}
GEAR_TIP_R = {"Gs": 0.011, "Gm": 0.021, "Gl": 0.031}


@dataclass(frozen=True)
class Tray:
    name: str
    centre: tuple               # world (x, y) of its top's centre
    yaw: float                  # its x from the world's x [rad]
    length: float
    width: float
    slots: dict                 # task -> (x, y) in the tray's frame
    markers: dict               # ArUco id -> (x, y) in the tray's frame

    def to_world(self, xy, z=TOP_Z):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.centre[0] + c * xy[0] - s * xy[1], self.centre[1] + s * xy[0] + c * xy[1], z])

    @property
    def quat(self):
        return axis_angle_quat([0.0, 0.0, 1.0], self.yaw)


PEG_PITCH, PEG_ROW = 0.044, 0.025          # along (a finger's 28 mm width + margin) and across (fingers + stroke)
GEAR_X = {"Gl": -0.062, "Gm": 0.020, "Gs": 0.082}   # rims 30 mm apart: a finger (12 mm) and a margin each side
TRAYS = (
    Tray("pegs", centre=(0.150, 0.255), yaw=0.0, length=0.262, width=0.110,
         slots={**{t: ((k - 1.5) * PEG_PITCH, PEG_ROW) for k, t in enumerate(("R4", "R8", "R12", "R16"))},
                **{t: ((k - 1.5) * PEG_PITCH, -PEG_ROW) for k, t in enumerate(("P4", "P8", "P12", "P16"))}},
         markers={4: (-0.106, 0.0), 5: (0.106, 0.0)}),
    Tray("gears", centre=(0.160, -0.255), yaw=0.0, length=0.300, width=0.110,
         slots={t: (x, 0.0) for t, x in GEAR_X.items()},
         markers={6: (-0.125, 0.0), 7: (0.125, 0.0)}),
)
TRAY_OF = {t: tray for tray in TRAYS for t in tray.slots}
KITTED = tuple(TRAY_OF)                     # the tasks whose parts wait in a tray


def slot_pose(task_name):
    """(pos, quat wxyz) in the world of a part waiting in its slot: a peg upright on its pocket's floor, a gear flat
    on the tray's top around its pin (a gear's frame is its gear set's: its axis at the first keypoint's x)."""
    tray = TRAY_OF[task_name]
    xy = tray.slots[task_name]
    if TASKS[task_name].family == "gear":
        kp = TASKS[task_name].keypoints[0]
        # the gear's bottom face 5 mm above its frame (gears.py FACE_Z)
        pos = tray.to_world(xy, TOP_Z - 0.005) - quat_to_mat(tray.quat) @ np.array([kp[0], 0.0, 0.0])
        return pos, tray.quat
    return tray.to_world(xy, FLOOR_Z), tray.quat


def pocket_half(task_name):
    hx, hy = PEG_HALF[task_name]
    return hx + POCKET_CLEARANCE, hy + POCKET_CLEARANCE


def _boxes_around(length, width, holes):
    """Axis-aligned boxes (centre x, y, half x, half y) covering the rectangle (centred) minus the holes (x0, x1, y0,
    y1): the grid of all edges, its free cells merged along x, then equal runs along y."""
    xs = sorted({-length / 2, length / 2, *[v for h in holes for v in h[:2]]})
    ys = sorted({-width / 2, width / 2, *[v for h in holes for v in h[2:]]})

    def free(i, j):
        cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
        return not any(h[0] < cx < h[1] and h[2] < cy < h[3] for h in holes)
    runs = []                                # per row j: [(i0, i1)] free runs along x
    for j in range(len(ys) - 1):
        row, i = [], 0
        while i < len(xs) - 1:
            if free(i, j):
                i0 = i
                while i < len(xs) - 1 and free(i, j):
                    i += 1
                row.append((i0, i))
            else:
                i += 1
        runs.append(row)
    boxes, open_ = [], {}                    # (i0, i1) -> first row
    for j in range(len(ys)):
        row = set(runs[j]) if j < len(runs) else set()
        for r in list(open_):
            if r not in row:
                j0 = open_.pop(r)
                x0, x1, y0, y1 = xs[r[0]], xs[r[1]], ys[j0], ys[j]
                boxes.append(((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2))
        for r in row:
            open_.setdefault(r, j)
    return boxes


def tray_geoms(tray: Tray):
    """The tray's collision geoms in the world (MuJoCo geom dicts): its body from the table plane to its floor level,
    its top layer around the pockets as boxes, the pins as cylinders."""
    q = tray.quat
    geoms = [dict(type="box", size=[tray.length / 2, tray.width / 2, FLOOR_Z / 2],
                  pos=tray.to_world((0.0, 0.0), FLOOR_Z / 2).tolist(), quat=q.tolist())]
    holes = []
    for t, (x, y) in tray.slots.items():
        if t in PEG_HALF:
            hx, hy = pocket_half(t)
            holes.append((x - hx, x + hx, y - hy, y + hy))
    for cx, cy, hx, hy in _boxes_around(tray.length, tray.width, holes):
        geoms.append(dict(type="box", size=[hx, hy, POCKET_DEPTH / 2],
                          pos=tray.to_world((cx, cy), FLOOR_Z + POCKET_DEPTH / 2).tolist(), quat=q.tolist()))
    for t, xy in tray.slots.items():
        if t in GEAR_TIP_R:
            geoms.append(dict(type="cylinder", size=[PIN_R, PIN_HEIGHT / 2],
                              pos=tray.to_world(xy, TOP_Z + PIN_HEIGHT / 2).tolist()))
    return geoms


def marker_pose(marker_id):
    """World (centre, x axis) of a tray's marker on its top."""
    for tray in TRAYS:
        if marker_id in tray.markers:
            return tray.to_world(tray.markers[marker_id]), quat_to_mat(tray.quat)[:, 0]
    raise KeyError(marker_id)


def slot_points(task_name, n, rng, radius=0.035):
    """n world points on a slot's exposed surfaces within `radius` of it (a disassembly task's mating geometry for
    the policy's point cloud, obs.py): its pocket's walls and floor, or its pin and the tray's top around it."""
    tray = TRAY_OF[task_name]
    centre = tray.to_world(tray.slots[task_name])
    boxes, pts = [], []
    for g in tray_geoms(tray):
        if g["type"] == "box":
            R = quat_to_mat(np.asarray(g["quat"]))
            boxes.append((np.asarray(g["pos"]), R, np.asarray(g["size"])))
    for pos, R, h in boxes:                 # each face, area-weighted
        for ax in range(3):
            for sgn in (-1.0, 1.0):
                u, v = [k for k in range(3) if k != ax]
                area = 4 * h[u] * h[v]
                m = max(1, int(round(area / 4e-6)))         # ~1 sample per 4 mm^2
                local = rng.uniform(-1, 1, (m, 3)) * h
                local[:, ax] = sgn * h[ax]
                pts.append(local @ R.T + pos)
    for t, xy in tray.slots.items():
        if t == task_name and t in GEAR_TIP_R:
            m = int(2 * np.pi * PIN_R * PIN_HEIGHT / 4e-6) + 1
            th, z = rng.uniform(0, 2 * np.pi, m), rng.uniform(0, PIN_HEIGHT, m)
            c = tray.to_world(xy, TOP_Z)
            pts.append(np.c_[c[0] + PIN_R * np.cos(th), c[1] + PIN_R * np.sin(th), c[2] + z])
            r = PIN_R * np.sqrt(rng.uniform(0, 1, m // 4 + 1)); th = rng.uniform(0, 2 * np.pi, len(r))
            pts.append(np.c_[c[0] + r * np.cos(th), c[1] + r * np.sin(th), np.full(len(r), c[2] + PIN_HEIGHT)])
    P = np.concatenate(pts)
    P = P[(np.hypot(P[:, 0] - centre[0], P[:, 1] - centre[1]) < radius) & (P[:, 2] > FLOOR_Z - 1e-4)]
    exposed = np.ones(len(P), bool)          # (not inside another box: faces shared between boxes are internal)
    for pos, R, h in boxes:
        local = (P - pos) @ R
        exposed &= ~(np.abs(local) < h - 1e-5).all(1)
    P = P[exposed]
    return P[rng.choice(len(P), n, replace=len(P) < n)]
