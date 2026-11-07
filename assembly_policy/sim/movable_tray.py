"""The movable kitting tray: one compact tray for the three tagged parts (R16, P16, the large gear) that may stand anywhere within
the Piper's reach, on the table beside the board or on the board itself, at any yaw. Unlike kit_tray.py's two fixed trays, nothing
here assumes where it is: every function takes the tray's pose (TrayPose), and a camera finds that pose from its four ArUco markers.

Markers: DICT_4X4_50 ids 40-43 (MARKER_IDS). Ids 0-33 are all taken by the board (0-3) and the parts' tag sets (marker_parts 10-21,
marker_parts_v3 8, 9, 22-33, its first_release_ids variant 4-9, 22-29), and kit_tray.py's trays used 4-7, which the printed gear
(4, 5, 7) and round peg (6) of the first_release_ids set also carry. The markers are flush inlays in the tray's top, so a finger may
touch them; none lies under the gear, which would hide it.

A tray's frame: the centre of its top, x along its length (from the gear towards the pegs), z up. TrayPose: the frame's world x, y,
its yaw, and the world z of the tray's underside (BOARD_BASE_Z on the board's top, TABLE_BASE_Z on the real table, which is the board's
20 mm feet under the simulation's table plane).

Slots (the tray's frame, mm): the gear flat around a 9.5 mm pin at (-45, 0) (as the board's gear shafts); R16 and P16 upright in
15 mm deep pockets at (25, 25) and (25, -25) (P16's long side along x), as kit_tray.py's spacing: a finger's width and a stroke
apart, the gear's rim 35 mm from the pockets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .robot import axis_angle_quat, quat_to_mat
from .tasks import TASKS

LENGTH, WIDTH, HEIGHT = 0.174, 0.124, 0.018        # m; HEIGHT: the pockets' depth and a 3 mm floor
POCKET_DEPTH, POCKET_CLEARANCE = 0.015, 0.0003     # per side around a peg (+ the print's compensation), as kit_tray.py
PIN_R, PIN_HEIGHT = 0.00475, 0.008
MARKER_SIZE = 0.020                                # a marker's black square; with its one-cell white margin 26.7 mm
MARKER_IDS = (40, 41, 42, 43)
MARKERS = {40: (0.070, 0.040), 41: (0.070, -0.040), 42: (-0.045, -0.0465), 43: (-0.045, 0.0465)}
SLOTS = {"Gl": (-0.045, 0.0), "R16": (0.025, 0.025), "P16": (0.025, -0.025)}
PEG_HALF = {"R16": (0.008, 0.008), "P16": (0.008, 0.005)}
# R16's pocket is printed round (build_movable_tray.py); the simulation keeps it square (tray_geoms' boxes): a round peg touches
# a round pocket of radius 8 mm + clearance only where it touches the square's walls at that distance
ROUND_POCKETS = ("R16",)
GEAR_TIP_R = {"Gl": 0.031}
TASKS_IN_TRAY = tuple(SLOTS)
BOARD_BASE_Z = 0.009                               # the board's top in the simulation's world
TABLE_BASE_Z = -0.020                              # the real table: the board stands on 20 mm feet on it


@dataclass(frozen=True)
class TrayPose:
    x: float
    y: float
    yaw: float
    base_z: float = BOARD_BASE_Z

    @property
    def top_z(self):
        return self.base_z + HEIGHT

    @property
    def quat(self):
        return axis_angle_quat([0.0, 0.0, 1.0], self.yaw)

    def to_world(self, xy, z=None):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([self.x + c * xy[0] - s * xy[1], self.y + s * xy[0] + c * xy[1], self.top_z if z is None else z])

    @staticmethod
    def from_marker_poses(found):
        """The tray's pose from markers seen in the world: {id: (centre (3,), x axis (3,))} for any of MARKER_IDS (two or more for
        a good yaw). A least-squares fit of the markers' layout to their centres, its yaw also from their x axes."""
        ids = [i for i in found if i in MARKERS]
        if not ids:
            raise ValueError("no tray marker")
        local = np.array([MARKERS[i] for i in ids])
        world = np.array([np.asarray(found[i][0], float) for i in ids])
        angles = [math.atan2(found[i][1][1], found[i][1][0]) for i in ids]
        if len(ids) >= 2:                       # 2D Procrustes on the centres
            a, b = local - local.mean(0), world[:, :2] - world[:, :2].mean(0)
            angles.append(math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()))
        yaw = math.atan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
        c, s = math.cos(yaw), math.sin(yaw)
        rotated = local @ np.array([[c, s], [-s, c]])
        x, y = (world[:, :2] - rotated).mean(0)
        return TrayPose(float(x), float(y), float(yaw), float(world[:, 2].mean() - HEIGHT))


def slot_pose(task_name, pose: TrayPose):
    """(pos, quat wxyz) in the world of a part waiting in its slot: a peg upright on its pocket's floor, the gear flat on the tray's
    top around its pin (a gear's frame is its gear set's: its axis at the first keypoint's x; its bottom face 5 mm above it)."""
    xy = SLOTS[task_name]
    if TASKS[task_name].family == "gear":
        kp = TASKS[task_name].keypoints[0]
        pos = pose.to_world(xy, pose.top_z - 0.005) - quat_to_mat(pose.quat) @ np.array([kp[0], 0.0, 0.0])
        return pos, pose.quat
    return pose.to_world(xy, pose.top_z - POCKET_DEPTH), pose.quat


def snap_to_slot(task_name, p, R, pose: TrayPose, max_xy=0.012, max_tilt_deg=15.0):
    """A part seen near its slot, put exactly in it (p, R: the part's position and rotation, the simulation's world): the gear's axis
    on the pin (a 9.5 mm pin in its 10 mm bore: a seen pose off by more than 0.25 mm would set it on top of the pin), lying flat on
    the tray's top, its turn about its axis as seen (the teeth's phase); a peg upright on its pocket's floor, the rectangular one
    turned as the pocket (the nearer of the two ways). Returns (p, R, snapped): unchanged unless the part is within max_xy of its
    slot and tilted at most max_tilt_deg (else it is not in the slot, and stays where it is seen)."""
    base = task_name.split("-")[0]
    if base not in SLOTS:
        return p, R, False
    p, R = np.asarray(p, float), np.asarray(R, float)
    if math.degrees(math.acos(max(-1.0, min(1.0, float(R[2, 2]))))) > max_tilt_deg:
        return p, R, False
    yaw = math.atan2(R[1, 0], R[0, 0])
    task = TASKS[base]
    if task.family == "gear":
        k = np.array([task.keypoints[0][0], 0.0, 0.0])
        axis, target = p + R @ k, pose.to_world(SLOTS[base], pose.top_z - 0.005)
        if np.linalg.norm(axis[:2] - target[:2]) > max_xy:
            return p, R, False
        Rl = quat_to_mat(axis_angle_quat([0.0, 0.0, 1.0], yaw))
        return target - Rl @ k, Rl, True
    sp, _ = slot_pose(base, pose)
    if np.linalg.norm(p[:2] - sp[:2]) > max_xy:
        return p, R, False
    if base.startswith("P"):            # (the rectangular peg: the pocket's turn, or half a turn more)
        d = (yaw - pose.yaw + math.pi / 2) % math.pi - math.pi / 2
        yaw = yaw - d
    return np.asarray(sp, float), quat_to_mat(axis_angle_quat([0.0, 0.0, 1.0], yaw)), True


LIFT_HEIGHT = 0.10                 # m: a pick-up task's goal, its part this far straight up from its slot
LIFT_TOLERANCE = 0.05              # m: success when every keypoint is at most this far below its goal's height (any lateral
                                   # offset): the part at least LIFT_HEIGHT - LIFT_TOLERANCE = 5 cm above its slot
LIFT_REWARD_HEIGHT = 0.10          # m: a pick-up task's shaping reward grows with the part's height above its slot up to this
LIFT_MAX_HEIGHT = 0.15             # m: a part lifted higher than this above its slot is a safety failure (ends the episode)
LIFT_HOLD_S = 0.5                  # s: ... and stays there this long: a part flung through the goal (the first lift policy learnt to
                                   # flick the gear up through it) does not count; one that stays there for 0.5 s is held


def lift_goal(task_name, pose: TrayPose):
    """(pos, quat wxyz) of a pick-up task's goal (tasks.LIFT_TASKS): its part as in its slot, LIFT_HEIGHT higher."""
    pos, quat = slot_pose(task_name, pose)
    return pos + np.array([0.0, 0.0, LIFT_HEIGHT]), quat


def lift_goal_keypoints(task_name, trays):
    """The goal keypoints (n, k, 3) of a pick-up task for n tray poses ((n, 4) [x, y, yaw, base_z]), for the environments."""
    kp = np.asarray(TASKS[task_name].keypoints)
    out = []
    for row in np.asarray(trays, float).reshape(-1, 4):
        pos, quat = lift_goal(task_name, TrayPose(*row))
        out.append(pos + kp @ quat_to_mat(quat).T)
    return np.asarray(out)


def pocket_half(task_name):
    hx, hy = PEG_HALF[task_name]
    return hx + POCKET_CLEARANCE, hy + POCKET_CLEARANCE


def tray_geoms(pose: TrayPose):
    """The tray's collision geoms in the world (MuJoCo geom dicts): its body from its underside to the pockets' floors, its top
    layer around the pockets as boxes, the pin as a cylinder."""
    from .kit_tray import _boxes_around
    q = pose.quat
    floor = pose.top_z - POCKET_DEPTH
    geoms = [dict(type="box", size=[LENGTH / 2, WIDTH / 2, (floor - pose.base_z) / 2],
                  pos=pose.to_world((0.0, 0.0), (pose.base_z + floor) / 2).tolist(), quat=q.tolist())]
    holes = []
    for t, (x, y) in SLOTS.items():
        if t in PEG_HALF:
            hx, hy = pocket_half(t)
            holes.append((x - hx, x + hx, y - hy, y + hy))
    for cx, cy, hx, hy in _boxes_around(LENGTH, WIDTH, holes):
        geoms.append(dict(type="box", size=[hx, hy, POCKET_DEPTH / 2],
                          pos=pose.to_world((cx, cy), floor + POCKET_DEPTH / 2).tolist(), quat=q.tolist()))
    for t, xy in SLOTS.items():
        if t in GEAR_TIP_R:
            geoms.append(dict(type="cylinder", size=[PIN_R, PIN_HEIGHT / 2],
                              pos=pose.to_world(xy, pose.top_z + PIN_HEIGHT / 2).tolist()))
    return geoms


def marker_pose(marker_id, pose: TrayPose):
    """World (centre, x axis) of one of the tray's markers."""
    return pose.to_world(MARKERS[marker_id]), quat_to_mat(pose.quat)[:, 0]


def footprint(pose: TrayPose):
    """The tray's four corners in the world's xy (counter-clockwise)."""
    return np.array([pose.to_world((sx * LENGTH / 2, sy * WIDTH / 2))[:2] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def check_layout():
    """The layout's own consistency (mm): markers inside the tray and clear of each other, of the pockets and of the gear (which
    would hide them), the pockets and pin inside the tray, the gear's rim inside it and a finger's clearance from the pockets.
    Returns a list of problems (empty: fine)."""
    problems = []
    white = MARKER_SIZE * 8 / 6 / 2                 # a marker's half side with its white margin

    def inside(x, y, hx, hy, margin=0.002):
        return abs(x) + hx <= LENGTH / 2 - margin and abs(y) + hy <= WIDTH / 2 - margin

    def box_circle(x, y, h, cx, cy, r):
        dx, dy = max(abs(cx - x) - h, 0.0), max(abs(cy - y) - h, 0.0)
        return math.hypot(dx, dy) < r
    for i, (x, y) in MARKERS.items():
        if not inside(x, y, white, white):
            problems.append(f"marker {i} not inside the tray")
        for j, (x2, y2) in MARKERS.items():
            if j > i and abs(x - x2) < 2 * white and abs(y - y2) < 2 * white:
                problems.append(f"markers {i} and {j} overlap")
        for t, (sx, sy) in SLOTS.items():
            if t in GEAR_TIP_R and box_circle(x, y, white, sx, sy, GEAR_TIP_R[t] + 0.001):
                problems.append(f"marker {i} under the gear")
            if t in PEG_HALF:
                hx, hy = pocket_half(t)
                if abs(x - sx) < white + hx + 0.002 and abs(y - sy) < white + hy + 0.002:
                    problems.append(f"marker {i} on {t}'s pocket")
    for t, (x, y) in SLOTS.items():
        if t in PEG_HALF and not inside(x, y, *pocket_half(t), margin=0.004):
            problems.append(f"{t}'s pocket too near the edge")
        if t in GEAR_TIP_R:
            if not inside(x, y, GEAR_TIP_R[t], GEAR_TIP_R[t], margin=0.0):
                problems.append(f"{t} overhangs the tray")
            for p, (px, py) in SLOTS.items():
                if p in PEG_HALF and math.hypot(px - x, py - y) - GEAR_TIP_R[t] - max(pocket_half(p)) < 0.028:
                    problems.append(f"{t}'s rim within a finger (28 mm) of {p}")
    return problems


# ---------------------------------------------------------------- placement
R_MIN, R_MAX = 0.15, 0.40          # m from the arm's base: the slots where the Piper reaches pointing down (the board's goals 0.20-0.42)
CORNER_R_MIN = 0.11                # no corner of the tray nearer the base (the pedestal)
ANGLE_MAX = math.radians(120)      # the tray's centre within this of the arm's x axis (in front and to the sides)
EDGE_MARGIN = 0.005                # a tray on the board this far inside the real plate's edge; one beside it, off the board
FIXTURE_MARGIN = 0.012             # from any fixture on the board
GOAL_KEEPOUT = 0.070               # the tray's footprint this far from the task's goal (its hole, shaft or bolt)
PARKED = TrayPose(0.0, 0.0, 0.0, -1.0)   # out of reach under the table: a scene without a tray in use
# the fixtures on the user's printed board (build_task_plate.py: the plate's holes, the four NIST bolts screwed in, the gear base
# bolted on); with the movable tray, the simulation's board carries only these (and the task's own fixture)
REAL_BOARD_FIXTURES = ("bolt_m4", "bolt_m8", "bolt_m12", "bolt_m_16", "gear_base")


def real_plate_world():
    """The printed plate's outline in the simulation's world (xy, m), from its fit to the scene (print/$ASSEMBLENIST_PLATE/markers.json)."""
    import json
    import os

    from .tasks import ROOT, SCENE_TO_WORLD
    plate = os.environ.get("ASSEMBLENIST_PLATE", "task_plate_v2")      # (the printed board on the cell; task_plate: the first print)
    fit = json.loads((ROOT / "print" / plate / "markers.json").read_text())["plate_to_scene"]
    R, t = np.asarray(fit["R"]), np.asarray(fit["t_mm"])
    corners = np.array([[0, 0], [318, 0], [318, 316], [0, 316]], float)   # the plate (task_plate_top.npz's bounds), mm
    s = (np.linalg.inv(R) @ (corners - t).T).T / 1000                      # (scene_y, -scene_x)
    return np.c_[-s[:, 1], s[:, 0]] + SCENE_TO_WORLD[:2]


_OBSTACLES = None


def _obstacles():
    """(the real plate, the simulation's board square, {fixture prim: its footprint}) as shapely geometry in the world's xy."""
    global _OBSTACLES
    if _OBSTACLES is None:
        from shapely.geometry import MultiPoint, Polygon, box

        from .robot import quat_to_mat
        from .scene import hull_vertices
        from .tasks import BOARD_CENTER_WORLD_X, BOARD_FIXTURES, BOARD_HALF, scene_pose
        fixtures = {}
        for prim, stem in BOARD_FIXTURES.items():       # (all of them: placement_ok keeps to the ones the scene has)
            pos, quat = scene_pose(prim)
            v = hull_vertices(stem) @ quat_to_mat(quat).T + pos
            fixtures[prim] = MultiPoint(v[:, :2]).convex_hull
        board = box(BOARD_CENTER_WORLD_X - BOARD_HALF, -BOARD_HALF, BOARD_CENTER_WORLD_X + BOARD_HALF, BOARD_HALF)
        _OBSTACLES = (Polygon(real_plate_world()), board, fixtures)
    return _OBSTACLES


def placement_ok(pose: TrayPose, task_name, base_xy):
    """Whether the tray may stand there for this task (task_name: the task being trained, whose goal it must keep clear of):
    its slots within reach, its footprint clear of the arm's pedestal, and either wholly on the real plate (base_z on the board)
    clear of every fixture and of the task's goal, or wholly off the simulation's board (base_z on the table)."""
    from shapely.geometry import Point, Polygon

    from .tasks import TASKS, scene_pose
    base_xy = np.asarray(base_xy, float)[:2]
    for xy in SLOTS.values():
        r = np.linalg.norm(pose.to_world(xy)[:2] - base_xy)
        if not R_MIN <= r <= R_MAX:
            return False
    corners = footprint(pose)
    if np.min(np.linalg.norm(corners - base_xy, axis=1)) < CORNER_R_MIN:
        return False
    plate, board, fixtures = _obstacles()
    tray = Polygon(corners)
    if abs(pose.base_z - BOARD_BASE_Z) < 1e-6:
        if not tray.within(plate.buffer(-EDGE_MARGIN)):
            return False
        present = set(REAL_BOARD_FIXTURES) | {TASKS[task_name].fixture_scene}
        if any(tray.distance(f) < FIXTURE_MARGIN for prim, f in fixtures.items() if prim in present):
            return False
        goal = scene_pose(TASKS[task_name].part_scene)[0][:2]
        return tray.distance(Point(goal)) >= GOAL_KEEPOUT
    return tray.distance(board) >= EDGE_MARGIN


def sample_pose(task_name, rng, base_xy, on_board=0.5, tries=2000):
    """A random tray pose for an episode of task_name (placement_ok): on the board with probability on_board (when there is room),
    else beside it; any yaw. Rejection sampling over the reach band."""
    base_xy = np.asarray(base_xy, float)[:2]
    wanted = [BOARD_BASE_Z, TABLE_BASE_Z] if rng.random() < on_board else [TABLE_BASE_Z, BOARD_BASE_Z]
    for base_z in wanted:
        for _ in range(tries):
            r = math.sqrt(rng.uniform(R_MIN ** 2, R_MAX ** 2))
            a = rng.uniform(-ANGLE_MAX, ANGLE_MAX)
            pose = TrayPose(float(base_xy[0] + r * math.cos(a)), float(base_xy[1] + r * math.sin(a)),
                            float(rng.uniform(-math.pi, math.pi)), base_z)
            if placement_ok(pose, task_name, base_xy):
                return pose
    raise RuntimeError(f"no room for the tray in {task_name}'s scene")


def slot_points(task_name, n, rng, pose: TrayPose = TrayPose(0.0, 0.0, 0.0, 0.0), radius=0.035, lift=0.0):
    """n world points on a slot's exposed surfaces within `radius` of it, raised by `lift`: its pocket's walls and floor or its pin,
    and the tray's top around it (a pick-up task's target for the policy's point cloud, rl/obs.py: the slot LIFT_HEIGHT up, in the
    tray's frame at the default pose, which the observation then moves with each episode's tray)."""
    centre = pose.to_world(SLOTS[task_name])
    boxes, pts = [], []
    for g in tray_geoms(pose):
        if g["type"] == "box":
            boxes.append((np.asarray(g["pos"]), quat_to_mat(np.asarray(g["quat"])), np.asarray(g["size"])))
    for pos, R, h in boxes:                 # each face, area-weighted
        for ax in range(3):
            for sgn in (-1.0, 1.0):
                u, v = [k for k in range(3) if k != ax]
                m = max(1, int(round(4 * h[u] * h[v] / 4e-6)))         # ~1 sample per 4 mm^2
                local = rng.uniform(-1, 1, (m, 3)) * h
                local[:, ax] = sgn * h[ax]
                pts.append(local @ R.T + pos)
    if task_name in GEAR_TIP_R:
        m = int(2 * np.pi * PIN_R * PIN_HEIGHT / 4e-6) + 1
        th, z = rng.uniform(0, 2 * np.pi, m), rng.uniform(0, PIN_HEIGHT, m)
        pts.append(np.c_[centre[0] + PIN_R * np.cos(th), centre[1] + PIN_R * np.sin(th), centre[2] + z])
        r = PIN_R * np.sqrt(rng.uniform(0, 1, m // 4 + 1)); th = rng.uniform(0, 2 * np.pi, len(r))
        pts.append(np.c_[centre[0] + r * np.cos(th), centre[1] + r * np.sin(th), np.full(len(r), centre[2] + PIN_HEIGHT)])
    P = np.concatenate(pts)
    floor = pose.top_z - POCKET_DEPTH
    P = P[(np.hypot(P[:, 0] - centre[0], P[:, 1] - centre[1]) < radius) & (P[:, 2] > floor - 1e-4)]
    exposed = np.ones(len(P), bool)          # (not inside another box: faces shared between boxes are internal)
    for pos, R, h in boxes:
        exposed &= ~(np.abs((P - pos) @ R) < h - 1e-5).all(1)
    P = P[exposed]
    return P[rng.choice(len(P), n, replace=len(P) < n)] + np.array([0.0, 0.0, lift])


def tray_transform_torch(points, tray):
    """Points (B, k, 3) given in the frame of a tray at TrayPose(0, 0, 0, 0) moved to each row's tray (B, 4) [x, y, yaw, base_z]."""
    import torch
    c, s = torch.cos(tray[:, 2, None]), torch.sin(tray[:, 2, None])
    x, y = points[..., 0], points[..., 1]
    return torch.stack([tray[:, 0, None] + c * x - s * y, tray[:, 1, None] + s * x + c * y, points[..., 2] + tray[:, 3, None]], -1)
