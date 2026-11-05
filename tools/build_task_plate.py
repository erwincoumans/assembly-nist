"""The NIST task board's plate, 3D-printable (FDM, PLA), its top as the simulation's board.

python tools/build_task_plate.py --plate GMC_Laser_Plate_H2D_trimmed_5mm.stl [--compensation 0.15] [--aruco 4]

From a printed copy of NIST's laser-cut plate (GMC_Laser_Plate.svg, trimmed to an H2D's single-nozzle bed): its outline
and its holes' positions. NIST's acrylic plate leaves the round peg holes as drilling pilots, the rectangular ones at
laser size (filed to fit) and the bolt holes as tap pilots, the plate on four 20 mm standoffs (assembly_instructions_v4
.pdf). This one is ready as printed:
  - the deck 9 mm thick (NIST's and the simulation's board)
  - the eight peg holes at the simulation's sizes + --compensation (FDM holes print small), a rectangle's long side as
    the given plate's, with corner reliefs, a --mouth-chamfer at the top, and a --peg-floor under each: a peg stops
    9 mm in, as on the simulation's board (resting on its table)
  - the four bolt holes threaded (ISO coarse M4, M8, M12, M16, + --thread-clearance): NIST's fully threaded bolts
    (M4 x 16, M8 x 18, M12 x 20, M16 x 25, socket head), screwed in from below up to their heads, stand as the
    simulation's (6.9 / 8.9 / 10.8 / 15.6 mm above the top); a longer bolt (--bolt-length) takes a printed spacer
    under its head (bolt_spacer_*.stl)
    (thread_coupon.stl: the four threads in a 9 mm bar, to try the bolts and --thread-clearance first)
  - the other holes: M3 (connectors) and M6 (gear plate) as clearance holes, the rest as given, + --compensation
  - --feet (NIST's standoffs: 20 mm under the plate): a --rim braced by buttresses every --buttress mm, and posts,
    open around the bolts' heads
  - --mounts N holes to bolt it to a table, through N of the feet's posts (midway between the board's task positions)
    whose top is free (no hole, fixture or marker over them): a --mount-hole through the post, grown to a
    --mount-boss, counterbored from the top so a bolt's head sits below it (M5: a socket head cap screw or a pan head,
    through the table or a wood screw into it). A plate printed without them can be drilled there (the posts are
    solid); edge_clamp.stl clamps a plate down at its edge instead (a screw into the table pulls the bar's lip down)
  - the gear base (gear_base.stl, the simulation's: a 150 x 75 x 5 mm plate, its three 9.5 mm shafts (+
    --shaft-compensation) 20 mm tall at the simulation's spacing (30.5 and 50.5 mm; NIST's 30 and 50 mesh tight), the
    gears' 10 mm bores slide on), bolted from below as NIST's gear plate: three M6 bolts (16 to 20 mm) through the
    plate's M6 holes into threads under the shafts (at the holes, within 0.7 mm of the shafts' axes). It overhangs
    the trimmed plate's edge as on the simulation's larger board
  - task_plate_top.npz: the plate's top for the simulation's viewer (nist_imgui.py draws it in place of the board)
  - --aruco N: ArUco markers (DICT_4X4_50, ids 0..N-1, --marker-size, in a one-cell white margin) inlaid
    --inlay-depth into the top, spread over the free board, as a second body for a second filament
    (task_plate_inlay.stl: its white; task_plate.stl then has the pockets); markers.json: their poses on the plate,
    in the simulation's scene frame and in each robot's world frame
  - --sim-peg-positions: the peg holes (as above) where the simulation's fixtures' holes are, not the given plate's
    (0.1 to 0.85 mm apart); print_sockets.py --keyed's sockets key into them (and stand as the simulation's fixtures)
  - --socket-pockets: the peg holes for print_sockets.py's sockets instead (the simulation's fixtures are 25 mm blocks
    standing on its board, their holes' mouths 9 mm up): a pocket for each socket's block (--socket-floor deep, less the fixture's lift), at the
    simulation's fixture's place and turn, and a hole through the deck for its locating pin; the socket then stands as
    the fixture (its 2 mm floor in the pocket: its hole's bottom at the board's top), fixed in place and turn. Printed
    upside down, a pocket's floor is a 25 mm bridge, open at the plate's edge for R4, R8, R12, P12, P16: a slicer flags
    those as floating cantilevers; prefer --sim-peg-positions with the keyed sockets
  - --inlay-x-range LO HI: the markers' white only within these plate x (mm): on a Bambu H2D, the plate's (black)
    filament on the right nozzle (bed x 25..350) and the white on the left (bed x 0..325); turned 180 degrees on the
    bed and anywhere in x 25..350, the plate's x < 25 is beyond the left nozzle: --inlay-x-range 26 318 (the STLs
    are then written so turned: the plate's x reversed, its x = 0 edge on the bed's right)
  - --marker-layout JSON: more markers (any DICT_4X4_50 ids, each its own size) at given plate positions, after the
    --aruco ones, inlaid the same way; markers.json gives every marker's size_mm (marker_size_mm stays --marker-size).
    tools/task_plate_marker_layout.json: 12 x 20 mm (ids 34-39, 44-49, the ones no part or tray carries), placed by
    metamorphysics' piper_board_marker_layout.py for 3+ markers in the wrist camera's view; with --out
    print/task_plate_v2
Written upside down for printing (the top on the bed: no supports; the chamfers and inlays in the first layers). The
plate's frame (mm) is the given STL's; its fit to the simulation's scene frame (from the 12 peg and bolt holes) is
printed and kept in markers.json.
"""
import argparse
import json
import sys
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_cdt
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from assembly_policy.sim.robot import quat_to_mat   # noqa: E402
from assembly_policy.sim.robot_spec import ROBOTS   # noqa: E402
from assembly_policy.sim.tasks import TASKS, load_obj, manifest   # noqa: E402
from print_sockets import SEGMENTS, hole_section, sim_hole, to_trimesh   # noqa: E402

PEGS = ["R4", "R8", "R12", "R16", "P4", "P8", "P12", "P16"]
BOLTS = {"N4": (4.0, 0.7, 16.0), "N8": (8.0, 1.25, 18.0), "N12": (12.0, 1.75, 20.0), "N16": (16.0, 2.0, 25.0)}
HEADS = {"N4": 10.0, "N8": 17.0, "N12": 24.0, "N16": 30.0}   # mm clear under a bolt: its socket or hex head, + 2
GEAR_SHAFTS = {"large": -30.25, "medium": 20.25, "small": 50.75}   # mm along the simulation's gear_base's x
DECK = 9.0
BOARD_HALF = 0.192                                            # the simulation's board (tasks.py)
# DICT_4X4_50's markers 0..7: their 4 x 4 inner cells row by row from the top, 1 white (cv2.aruco.generateImageMarker)
ARUCO_4X4_50 = ["1011010100110010", "0000111110011010", "0011001100101101", "1001100101000110",
                "0101010010011110", "0111100111001101", "1001111000101110", "1100010011110010"]


def plate_holes(path):
    """The given plate's outline and holes (centre, extent, polygon; mm), from its section at mid-height."""
    src = trimesh.load(path)
    loops = src.section(plane_origin=[0, 0, 0.5 * src.bounds[1, 2]], plane_normal=[0, 0, 1]).discrete
    outer = max(loops, key=lambda d: np.ptp(d[:, 0]) * np.ptp(d[:, 1]))
    holes = []
    for d in loops:
        if d is not outer:
            lo, hi = d[:, :2].min(0), d[:, :2].max(0)
            holes.append(dict(c=(lo + hi) / 2, size=hi - lo, poly=d[:, :2]))
    return outer[:, :2], holes


def scene_xy(task):
    """A task's fixture origin in the simulation's scene frame, as plate axes (mm): the plate's x is the scene's y,
    its y the scene's -x."""
    p = np.asarray(manifest()["scene"][TASKS[task].fixture_scene]["pos"]) * 1e3
    return np.array([p[1], -p[0]])


def fit_plate(holes):
    """The rigid map of scene_xy onto the given plate (rotation R, offset t), from the peg and bolt holes nearest to a
    first guess (the trimmed plate's crop of NIST's 384 mm board)."""
    tasks = PEGS + list(BOLTS)
    a = np.array([scene_xy(t) for t in tasks])
    guess = a + np.array([349.9, -38.4])
    match = {t: min(holes, key=lambda h: np.linalg.norm(h["c"] - g)) for t, g in zip(tasks, guess)}
    b = np.array([match[t]["c"] for t in tasks])
    ac, bc = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(ac.T @ bc)
    R = (u @ vt).T
    if np.linalg.det(R) < 0:
        R = (u @ np.diag([1, -1]) @ vt).T
    t = b.mean(0) - R @ a.mean(0)
    err = np.linalg.norm(a @ R.T + t - b, axis=1)
    return R, t, match, dict(zip(tasks, err))


def sim_protrusion(task):
    """How far the simulation's bolt stands above its board's top (mm)."""
    sc = manifest()["scene"]
    v, _ = load_obj(TASKS[task].fixture_asset)
    top = sc["nist_board"]["pos"][2] * 1e3
    return float(sc[TASKS[task].fixture_scene]["pos"][2] * 1e3 + v[:, 2].max() * 1e3 - top)


def thread_void(d, pitch, length, clearance, chamfer=0.6, n=96, per_turn=24):
    """The hole of an ISO metric internal thread (right-handed; basic profile, + clearance on the diameters) along
    z from 0 to length, chamfered at both ends: a section twisted by a turn per pitch."""
    R, r1 = (d + clearance) / 2, (d - 1.082532 * pitch + clearance) / 2

    def radius(u):          # u: axial distance from a root's middle (the internal thread's major diameter), 0..P/2
        if u <= pitch / 16:
            return R
        if u <= 3 * pitch / 8:
            return R - (u - pitch / 16) / (5 * pitch / 16) * (R - r1)
        return r1
    th = 2 * np.pi * np.arange(n) / n
    u = np.abs((th / (2 * np.pi) + 0.5) % 1.0 - 0.5) * pitch
    pts = [[radius(x) * np.cos(a), radius(x) * np.sin(a)] for x, a in zip(u, th)]
    turns = (length + 2.0) / pitch
    hole = mf.Manifold.extrude(mf.CrossSection([pts]), length + 2.0, n_divisions=int(turns * per_turn),
                               twist_degrees=360.0 * turns).translate([0, 0, -1.0])
    e = 0.2                 # (the cones start inside the thread, crossing it: none of its edges on theirs)
    for z0, r_lo, r_hi in ((-0.01, R + chamfer, R - e), (length - chamfer - e, R - e, R + chamfer)):
        hole = hole + mf.Manifold.cylinder(chamfer + e + 0.01, r_lo, r_hi, SEGMENTS).translate([0, 0, z0])
    return hole


def peg_section(task, plate_hole, comp, relief):
    """The peg's hole at the simulation's size, a rectangle's long side along the given plate's."""
    kind, *size = sim_hole(task)
    if kind == "rect" and (size[0] > size[1]) != (plate_hole["size"][0] > plate_hole["size"][1]):
        size = size[::-1]
    return kind, size, hole_section(kind, size, comp, relief)


def sim_socket(task, R, t):
    """The simulation's fixture for a peg on the plate: its hole's centre (plate mm) and the fixture's x axis (plate,
    unit), and how far above the board's top its underside is (mm). The fixture is a 25 mm block standing on the board,
    its hole's mouth 9 mm up (print_sockets.py's socket)."""
    sc = manifest()["scene"][TASKS[task].fixture_scene]
    v, f = load_obj(TASKS[task].fixture_asset)
    m = trimesh.Trimesh(v * 1e3, f, process=False)
    loops = m.section(plane_origin=[0, 0, 0.5 * (m.bounds[0, 2] + m.bounds[1, 2])], plane_normal=[0, 0, 1]).discrete
    hole = min(loops, key=lambda d: np.ptp(d[:, 0]))
    local = np.r_[(hole[:, :2].min(0) + hole[:, :2].max(0)) / 2, 0.0]
    rot = quat_to_mat(np.array(sc["quat_wxyz"]))
    p = rot @ local + np.asarray(sc["pos"]) * 1e3
    to_plate = lambda q: R @ np.array([q[1], -q[0]]) + t
    x = to_plate(rot[:, 0]) - to_plate(np.zeros(3))
    lift = float((v * 1e3 @ rot.T)[:, 2].min() + sc["pos"][2] * 1e3 - manifest()["scene"]["nist_board"]["pos"][2] * 1e3)
    return to_plate(p), x / np.linalg.norm(x), lift


def kept_diameter(d):
    """A hole kept from the given plate: M3 (3.0 / 3.3 mm laser holes) and M6 (6.5 mm) as clearance holes."""
    return 3.4 if d < 3.5 else 6.6 if 6.3 < d < 6.9 else d


def aruco_bits(marker_id):
    """A DICT_4X4_50 marker's 16 bits (row by row, 1 = white): the table's for 0..7, OpenCV's for the rest."""
    if marker_id < len(ARUCO_4X4_50):
        return ARUCO_4X4_50[marker_id]
    import cv2
    image = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), marker_id, 6)
    return "".join("1" if image[1 + i, 1 + j] > 127 else "0" for i in range(4) for j in range(4))


def marker_cells(marker_id, size):
    """A marker's white (its margin and white cells) as a section centred on the origin; size: its black square."""
    cell = size / 6
    white = mf.CrossSection.square([size + 2 * cell] * 2, center=True) - mf.CrossSection.square([size] * 2,
                                                                                                center=True)
    bits = aruco_bits(marker_id)
    cells = None
    for i in range(4):
        for j in range(4):
            if bits[4 * i + j] == "1":
                c = mf.CrossSection.square([cell, cell], center=True).translate([(j - 1.5) * cell, (1.5 - i) * cell])
                cells = c if cells is None else cells + c
    if cells is not None:            # (cells touching at a corner apart, by a hair)
        white = white + cells.offset(-0.01, mf.JoinType.Miter)
    return white


def free_map(outline, holes, R, t, clear, px=2, squares=(), circles=(), edge=0.0, x_range=None):
    """The board's free top (mm to the nearest obstacle, chessboard): obstacles the simulation's fixtures' footprints,
    every hole grown by `clear`, squares (centre, half side), circles (centre, radius) and what is outside the outline
    shrunk by edge - 1 mm (edge 0: the outline)."""
    w, h = (np.ceil(outline.max(0)) * px).astype(int)
    occ = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(occ)
    to_px = lambda q: [(x * px, y * px) for x, y in q]
    sc = manifest()["scene"]
    for task in TASKS.values():
        v, _ = load_obj(task.fixture_asset)
        e = sc[task.fixture_scene]
        s = (v @ quat_to_mat(np.array(e["quat_wxyz"])).T + np.array(e["pos"])) * 1e3
        q = np.c_[s[:, 1], -s[:, 0]] @ R.T + t
        draw.polygon(to_px(q[ConvexHull(q).vertices]), fill=255)
    for hole in holes:
        r = hole["size"].max() / 2 + clear
        draw.ellipse([tuple((hole["c"] - r) * px), tuple((hole["c"] + r) * px)], fill=255)
    for c, half in squares:
        draw.rectangle([tuple((np.asarray(c) - half) * px), tuple((np.asarray(c) + half) * px)], fill=255)
    for c, r in circles:
        draw.ellipse([tuple((np.asarray(c) - r) * px), tuple((np.asarray(c) + r) * px)], fill=255)
    if x_range is not None:         # (a two-nozzle print: the second filament's nozzle reaches only these x)
        draw.rectangle([(-1, -1), (x_range[0] * px, h + 1)], fill=255)
        draw.rectangle([(x_range[1] * px, -1), (w + 1, h + 1)], fill=255)
    inside = Image.new("L", (w, h), 0)
    polys = section_of(outline).offset(1.0 - edge, mf.JoinType.Round).to_polygons() if edge > 0 else [outline]
    for poly in polys:
        ImageDraw.Draw(inside).polygon(to_px(poly), fill=255)
    blocked = np.pad((np.asarray(occ) > 0) | (np.asarray(inside) == 0), 1, constant_values=True)
    return distance_transform_cdt(~blocked, metric="chessboard")[1:-1, 1:-1] / px


def spread(pts, n, centre):
    """n of pts, farthest-point: the first the farthest from centre."""
    chosen = [pts[np.argmax(np.linalg.norm(pts - centre, axis=1))]]
    while len(chosen) < n:
        d = np.min([np.linalg.norm(pts - c, axis=1) for c in chosen], axis=0)
        chosen.append(pts[np.argmax(d)])
    return np.array(chosen)


def place_markers(n, span, outline, holes, R, t, clear=12.0, edge=3.0, px=2, x_range=None):
    """n marker centres spread (farthest-point) over the board's free top: clear of the simulation's fixtures'
    footprints, of every hole by `clear` (nuts, fingers) and of the edge by `edge`."""
    free = free_map(outline, holes, R, t, clear, px, edge=edge, x_range=x_range)
    ys, xs = np.nonzero(free >= span / 2 + 1.0)
    pts = np.c_[xs, ys] / px
    if len(pts) == 0:
        raise SystemExit(f"no free {span:.0f} mm square on the board for a marker")
    return spread(pts, n, outline.mean(0))


def check_markers(markers, outline, holes, R, t, clear=12.0, edge=3.0, gap=2.0, px=2, x_range=None):
    """Every marker (id, centre, size) on the free top (as place_markers': clear of the fixtures, of the holes by `clear`,
    of the edge by `edge`), its white margin `gap` from any other's, its id once."""
    ids = [k for k, _, _ in markers]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"a marker id twice: {sorted(ids)}")
    free = free_map(outline, holes, R, t, clear, px, edge=edge, x_range=x_range)
    for i, (k, c, s) in enumerate(markers):
        y, x = int(round(c[1] * px)), int(round(c[0] * px))
        if not (0 <= y < free.shape[0] and 0 <= x < free.shape[1]) or free[y, x] < s * 2 / 3 + 1.0 - 1.0 / px:
            raise SystemExit(f"marker {k} at ({c[0]:.1f}, {c[1]:.1f}): no free {s * 4 / 3:.1f} mm square there")
        for k2, c2, s2 in markers[:i]:
            if np.abs(c - c2).max() < (s + s2) * 2 / 3 + gap:
                raise SystemExit(f"markers {k} and {k2} closer than {gap:g} mm")


POST_GRID = (46.0, 46.5, 75.0)     # the feet's posts: midway between the board's 75 mm grid of task positions (mm)


def post_positions(outline, holes):
    """The feet's posts: on POST_GRID, where no hole is near."""
    out = []
    for x in np.arange(POST_GRID[0], outline[:, 0].max() - 20, POST_GRID[2]):
        for y in np.arange(POST_GRID[1], outline[:, 1].max() - 20, POST_GRID[2]):
            c = np.array([x, y])
            if all(np.linalg.norm(c - h["c"]) > h["size"].max() / 2 + 12.0 for h in holes):
                out.append(c)
    return out


def place_mounts(n, boss, posts, outline, holes, R, t, squares, clear=6.0, px=2):
    """n of the posts for mounting holes, spread (the outer first): where the top is free over a boss (clear of the
    holes by `clear`, the fixtures and the markers' squares)."""
    free = free_map(outline, holes, R, t, clear, px, squares)
    ok = [c for c in posts if free[int(c[1] * px), int(c[0] * px)] >= boss / 2 + 1.0]
    if len(ok) < n:
        raise SystemExit(f"only {len(ok)} posts have a free top for a mounting hole")
    # the outer ring of posts first (away from where the robot works), then the inner ones
    lo, hi = outline.min(0), outline.max(0)
    outer = [c for c in ok if min(*(c - lo), *(hi - c)) < POST_GRID[2]]
    chosen = list(spread(np.array(outer), min(n, len(outer)), outline.mean(0))) if outer else []
    inner = [c for c in ok if not any(np.allclose(c, d) for d in chosen)]
    if len(chosen) < n:
        chosen += list(spread(np.array(inner), n - len(chosen), outline.mean(0)))
    return np.array(chosen)


def rim_points(plate, rim, spacing):
    """Points along the rim's inner edge, about `spacing` apart (the corners included)."""
    inner = max(plate.offset(-rim, mf.JoinType.Round).to_polygons(), key=len)
    seg = np.roll(inner, -1, 0) - inner
    length = np.linalg.norm(seg, axis=1)
    s = np.r_[0.0, np.cumsum(length)]
    n = max(4, int(round(s[-1] / spacing)))
    out = []
    for target in np.arange(n) * s[-1] / n:
        k = min(np.searchsorted(s, target, side="right") - 1, len(inner) - 1)
        out.append(inner[k] + seg[k] * (target - s[k]) / max(length[k], 1e-9))
    return out


def edge_clamp(hole, counterbore, plate_h, overlap=6.0, width=20.0, reach=26.0, bar=6.0):
    """A clamp for a plate without mounting holes, in its own frame (x away from the plate's edge, which is at x = 0;
    z up from the table): a bar whose lip rests on the plate's top edge (x -overlap..0) and whose heel stands on the
    table (x reach - 10..reach); a screw through the bar at x = 9 into the table pulls the lip down on the plate."""
    body = mf.Manifold.cube([overlap + reach, width, bar]).translate([-overlap, -width / 2, plate_h])
    body = body + mf.Manifold.cube([10.0, width, plate_h]).translate([reach - 10.0, -width / 2, 0])
    r, rc = hole / 2, counterbore / 2
    body = body - mf.Manifold.cylinder(plate_h + bar + 2, r, r, 48).translate([9.0, 0, -1])
    body = body - mf.Manifold.cylinder(2.0, rc, rc, 48).translate([9.0, 0, plate_h + bar - 1.5])
    return body


def gear_base(holes, shaft_compensation, thread_clearance):
    """The simulation's gear base (its frame; printed plate down) with M6 threads 12 mm up from its underside at
    `holes` (its frame, mm)."""
    plate_t, shaft_h, shaft_d, cham = 5.0, 20.0, 9.5 + shaft_compensation, 0.9
    body = mf.Manifold.cube([150.0, 75.0, plate_t]).translate([-75.0, -37.5, 0.0])
    for x in GEAR_SHAFTS.values():
        r = shaft_d / 2
        body = body + mf.Manifold.cylinder(shaft_h - cham + 0.01, r, r, SEGMENTS).translate([x, 0, plate_t])
        body = body + mf.Manifold.cylinder(cham, r, r - cham, SEGMENTS).translate([x, 0, plate_t + shaft_h - cham])
    for c in holes:
        body = body - thread_void(6.0, 1.0, 12.0, thread_clearance).translate([c[0], c[1], 0])
    return body


def section_of(poly):
    return mf.CrossSection([np.asarray(poly).tolist()], mf.FillRule.EvenOdd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plate", type=Path, required=True, help="the given plate's STL (its outline and holes)")
    ap.add_argument("--compensation", type=float, default=0.15, help="mm added to the holes (FDM PLA prints them small)")
    ap.add_argument("--thread-clearance", type=float, default=0.4, help="mm added to the threads' diameters")
    ap.add_argument("--mouth-chamfer", type=float, default=0.3, help="mm at the peg holes' mouths")
    ap.add_argument("--corner-relief", type=float, default=0.6, help="mm radius at a rectangular hole's corners")
    ap.add_argument("--peg-floor", type=float, default=2.0, help="mm under the peg holes (0: through holes)")
    ap.add_argument("--feet", type=float, default=20.0, help="mm under the plate (NIST's standoffs: 20)")
    ap.add_argument("--rim", type=float, default=5.0, help="mm, the feet's rim's width")
    ap.add_argument("--buttress", type=float, default=100.0, help="mm between the rim's buttresses (0: none)")
    ap.add_argument("--bolt-length", action="append", default=[], metavar="N8=20",
                    help="a bolt's length (mm) other than NIST's; a spacer under its head makes up the difference")
    ap.add_argument("--shaft-compensation", type=float, default=-0.1, help="mm added to the gear shafts' diameter")
    ap.add_argument("--mounts", type=int, default=6, help="holes to bolt the plate to a table (0: none)")
    ap.add_argument("--mount-hole", type=float, default=5.5, help="mm (M5 or a #10 wood screw)")
    ap.add_argument("--mount-counterbore", type=float, default=10.5, help="mm, for the bolt's head (or its washer)")
    ap.add_argument("--mount-counterbore-depth", type=float, default=6.0, help="mm below the top")
    ap.add_argument("--mount-boss", type=float, default=18.0, help="mm, the solid column around a mounting hole")
    ap.add_argument("--aruco", type=int, default=4, help="ArUco markers inlaid in the top (0: none)")
    ap.add_argument("--marker-size", type=float, default=30.0, help="mm, a marker's black square")
    ap.add_argument("--inlay-depth", type=float, default=1.0, help="mm, the markers' white")
    ap.add_argument("--inlay-x-range", type=float, nargs=2, metavar=("LO", "HI"),
                    help="plate mm: the markers' white within these x (a nozzle's reach on a two-nozzle printer)")
    ap.add_argument("--marker-layout", type=Path, help="JSON: more markers {markers: [{id, plate_mm, size_mm}]}")
    ap.add_argument("--socket-pockets", action="store_true",
                    help="the pegs' holes for print_sockets.py's sockets: a pocket for the 25 mm block, a hole for its pin")
    ap.add_argument("--sim-peg-positions", action="store_true",
                    help="the peg holes at the simulation's fixtures' places (not the given plate's, up to 0.85 mm off)")
    ap.add_argument("--socket-block", type=float, default=25.0, help="mm, the socket's block (print_sockets.BLOCK)")
    ap.add_argument("--socket-floor", type=float, default=2.0,
                    help="mm, the socket's floor (print_sockets --floor): the pocket is as deep, less how far the "
                         "simulation's fixture stands above its board (0.1-0.3 mm), so the socket's top is the fixture's")
    ap.add_argument("--pocket-clearance", type=float, default=0.3, help="mm added to the pocket's side")
    ap.add_argument("--pin-hole", type=float, default=6.0, help="mm (+ --compensation), for the socket's 5.8 mm pin")
    ap.add_argument("--out", type=Path, default=ROOT / "print/task_plate")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for old in [*a.out.glob("bolt_spacer_*.stl"), a.out / "task_plate_inlay.stl", a.out / "markers.json"]:
        old.unlink(missing_ok=True)          # (a previous run's, which this one may not write)
    outline, holes = plate_holes(a.plate)
    R, t, match, err = fit_plate(holes)
    print(f"plate {np.ptp(outline[:, 0]):.1f} x {np.ptp(outline[:, 1]):.1f} mm, {len(holes)} holes; fit to the "
          f"simulation's board: turned {np.degrees(np.arctan2(R[1, 0], R[0, 0])):+.2f} deg, offset "
          f"({t[0]:.1f}, {t[1]:.1f}) mm, hole errors {np.mean(list(err.values())):.2f} mean, "
          f"{max(err.values()):.2f} max ({max(err, key=err.get)})")
    special = {id(h) for h in match.values()}
    plate = section_of(outline)
    deck = plate
    for h in holes:
        if id(h) in special:
            continue
        if abs(h["size"][0] - h["size"][1]) < 0.2:
            deck = deck - mf.CrossSection.circle((kept_diameter(h["size"].max()) + a.compensation) / 2,
                                                 SEGMENTS).translate(h["c"].tolist())
        else:
            deck = deck - section_of(h["poly"]).offset(a.compensation / 2, mf.JoinType.Round)
    floors, cones, feet_clear = [], [], []
    print(f"{'peg':4s} {'hole mm (simulation + compensation)':38s} at (mm)")
    pockets, pocket_secs, moved, peg_secs = [], [], {}, []
    for task in PEGS:
        h = match[task]
        if a.socket_pockets:
            # the socket's pocket (its block + clearance, corner reliefs, a 0.4 mm step at the mouth against the first
            # layers' elephant's foot), its pin's hole through the deck, at the simulation's fixture
            c, x, lift = sim_socket(task, R, t)
            depth = a.socket_floor - lift
            ang = np.degrees(np.arctan2(x[1], x[0]))
            side = a.socket_block + a.pocket_clearance
            sec = hole_section("rect", [side, side], 0.0, 0.8).rotate(ang).translate(c.tolist())
            pockets.append(mf.Manifold.extrude(sec, depth + 1).translate([0, 0, DECK - depth]))
            pocket_secs.append(sec)
            pockets.append(mf.Manifold.extrude(sec.offset(0.4, mf.JoinType.Miter), 1.4).translate([0, 0, DECK - 0.4]))
            deck = deck - mf.CrossSection.circle((a.pin_hole + a.compensation) / 2, SEGMENTS).translate(c.tolist())
            print(f"{task:4s} socket pocket {side:.1f} mm square x {depth:.2f} deep (the socket's top "
                  f"{DECK - depth + a.socket_floor + 9.0 - DECK:.2f} mm up, the simulation's {lift + 9.0:.2f}), "
                  f"turned {ang:+.1f} deg, pin "
                  f"hole {a.pin_hole + a.compensation:.2f} mm at ({c[0]:.1f}, {c[1]:.1f}); NIST's hole "
                  f"{np.linalg.norm(c - h['c']):.2f} mm away")
            continue
        kind, size, cs = peg_section(task, h, a.compensation, a.corner_relief)
        hc = np.round(sim_socket(task, R, t)[0] * 20) / 20 if a.sim_peg_positions else h["c"]   # (0.05 mm grid)
        moved[id(h)] = hc
        void = mf.Manifold.extrude(cs, DECK + 1.0)      # (the hole and its chamfer at the origin, moved together: their
        cs = cs.translate(hc.tolist())                 #  edges then meet exactly, also in an STL's floats)
        peg_secs.append(cs)
        if a.peg_floor > 0:
            floors.append(mf.Manifold.extrude(cs.offset(4.0, mf.JoinType.Round) ^ plate, a.peg_floor).translate(
                [0, 0, -a.peg_floor]))
        if a.mouth_chamfer > 0:     # a 45-degree cone, from inside the hole (crossing its wall: no edges shared)
            c, e = a.mouth_chamfer, 0.1
            dims = [size[0] + a.compensation] * 2 if kind == "round" else [s + a.compensation for s in size]
            low = [(dd - 2 * e) / dd for dd in dims]
            sec = hole_section(kind, size, a.compensation, a.corner_relief).scale(low)
            if kind == "round":     # (its edges between the hole's: crossing them, not through its vertices)
                sec = sec.rotate(180.0 / SEGMENTS)
            else:                   # (its corner reliefs with other segments than the hole's, as above)
                w_, h_ = (s_ + a.compensation for s_ in size)
                r_ = a.corner_relief
                sec = mf.CrossSection.square([w_, h_], center=True)
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        sec = sec + mf.CrossSection.circle(r_, 37).translate([sx * (w_ / 2 - r_ * 0.3), sy * (h_ / 2 - r_ * 0.3)])
                sec = sec.scale(low)
            cone = mf.Manifold.extrude(sec,
                                       c + e + 0.01, scale_top=[(dd + 2 * c) / (dd - 2 * e) for dd in dims])
            void = void + cone.translate([0, 0, DECK - c - e])
        cones.append(void.translate([hc[0], hc[1], 0]))
        print(f"{task:4s} {kind + ' ' + ' x '.join(f'{s + a.compensation:.2f}' for s in size):38s} "
              f"({hc[0]:.1f}, {hc[1]:.1f})" + (f", the given plate's {np.linalg.norm(hc - h['c']):.2f} mm away"
                                                if a.sim_peg_positions else ""))
    lengths = dict(item.split("=") for item in a.bolt_length)
    threads, spacers = [], {}
    for task, (d, pitch, nist) in BOLTS.items():
        h = match[task]
        threads.append(thread_void(d, pitch, DECK, a.thread_clearance).translate([h["c"][0], h["c"][1], 0]))
        feet_clear.append(mf.CrossSection.circle(HEADS[task] / 2, SEGMENTS).translate(h["c"].tolist()))
        stand = sim_protrusion(task)
        length = float(lengths.get(task, nist))
        spacer = length - DECK - stand
        if spacer > 0.5:
            spacers[task] = spacer
        print(f"{task:4s} M{d:g} x {pitch:g} thread through the deck, at ({h['c'][0]:.1f}, {h['c'][1]:.1f}): an "
              f"M{d:g} x {length:g} bolt stands {length - DECK - spacers.get(task, 0.0):.1f} mm (the simulation's "
              f"{stand:.1f})" + (f", on a {spacer:.1f} mm spacer" if task in spacers else ""))
    body = mf.Manifold.extrude(deck, DECK)
    for f in floors:
        body = body + f
    cell = a.marker_size / 6
    centres = place_markers(a.aruco, a.marker_size + 2 * cell, outline, holes, R, t,
                            x_range=a.inlay_x_range) if a.aruco > 0 else []
    # every marker: (id, centre, size); the --aruco ones, then the layout's
    all_markers = [(k, np.asarray(c, float), a.marker_size) for k, c in enumerate(centres)]
    if a.marker_layout:
        for m in json.loads(a.marker_layout.read_text())["markers"]:
            all_markers.append((int(m["id"]), np.asarray(m["plate_mm"], float), float(m["size_mm"])))
    if all_markers:
        check_markers(all_markers, outline, holes, R, t, x_range=a.inlay_x_range)
    posts = post_positions(outline, holes)
    mounts = []
    if a.mounts > 0 and a.feet > 0:
        mounts = place_mounts(a.mounts, a.mount_boss, posts, outline, holes, R, t,
                              [(c, s * 2 / 3 + 2.0) for _, c, s in all_markers])
    if a.feet > 0:
        feet = plate - plate.offset(-a.rim, mf.JoinType.Round)
        buttresses = rim_points(plate, a.rim, a.buttress) if a.buttress > 0 else []
        for c in buttresses:        # (bracing the rim's wall: 7 mm round, half in it)
            feet = feet + mf.CrossSection.circle(7.0, 48).translate(c.tolist())
        for c in posts:
            feet = feet + mf.CrossSection.circle(6.0, 48).translate(c.tolist())
        for c in mounts:
            feet = feet + mf.CrossSection.circle(a.mount_boss / 2, 64).translate(c.tolist())
        for h in holes:             # (the holes open through the rim; nuts and heads under them)
            feet = feet - mf.CrossSection.circle(h["size"].max() / 2 + 3.5, 48).translate(moved.get(id(h), h["c"]).tolist())
        for c in feet_clear:
            feet = feet - c
        feet = feet ^ plate         # (within the outline: the plate keeps its size)
        body = body + mf.Manifold.extrude(feet, a.feet).translate([0, 0, -a.feet])
        print(f"feet {a.feet:g} mm: a {a.rim:g} mm rim with {len(buttresses)} buttresses, {len(posts)} posts")
    for v in threads + cones + pockets:
        body = body - v
    r, rc = a.mount_hole / 2, a.mount_counterbore / 2
    for c in mounts:                # the bolt's hole through deck and post, its head's counterbore from the top
        body = body - mf.Manifold.cylinder(DECK + a.feet + 2, r, r, 48).translate([c[0], c[1], -a.feet - 1])
        body = body - mf.Manifold.cylinder(a.mount_counterbore_depth + 1, rc, rc, 64).translate(
            [c[0], c[1], DECK - a.mount_counterbore_depth])
        print(f"mounting hole at ({c[0]:.1f}, {c[1]:.1f}) mm: {a.mount_hole:g} mm through {DECK + a.feet:g} mm, "
              f"counterbore {a.mount_counterbore:g} x {a.mount_counterbore_depth:g} mm")
    if a.feet > 0:
        to_trimesh(edge_clamp(a.mount_hole, a.mount_counterbore, DECK + a.feet)).export(a.out / "edge_clamp.stl")
    inlay, markers = None, []
    for k, c, size in all_markers:
        white = marker_cells(k, size).translate(c.tolist())
        piece = mf.Manifold.extrude(white, a.inlay_depth).translate([0, 0, DECK - a.inlay_depth])
        body = body - mf.Manifold.extrude(white, a.inlay_depth + 1.0).translate([0, 0, DECK - a.inlay_depth])
        inlay = piece if inlay is None else inlay + piece
        markers.append((k, c, size))
    # the plate's top for drawing it in the simulation (nist_imgui.py): the deck, top up, in the plate's frame (mm),
    # its markers' white, and the fit to the simulation's scene frame
    lo, hi = outline.min(0) - 1, outline.max(0) + 1
    top = to_trimesh(body ^ mf.Manifold.cube([hi[0] - lo[0], hi[1] - lo[1], DECK + 1]).translate([lo[0], lo[1], 0]))
    white = to_trimesh(inlay) if inlay is not None else trimesh.Trimesh(np.zeros((0, 3)), np.zeros((0, 3), int))
    np.savez_compressed(a.out / "task_plate_top.npz", deck_v=top.vertices, deck_f=top.faces, white_v=white.vertices,
                        white_f=white.faces, R=R, t=t, deck=DECK,
                        board_top_scene=manifest()["scene"]["nist_board"]["pos"][2])
    # upside down for printing: the top on the bed
    flip = np.array([[1, 0, 0, 0], [0, -1, 0, outline[:, 1].max()], [0, 0, -1, DECK], [0, 0, 0, 1]], dtype=float)
    if a.inlay_x_range:             # (turned about y instead: the plate's x reversed on the bed, its low x to the bed's right)
        flip = np.array([[-1, 0, 0, outline[:, 0].max()], [0, 1, 0, 0], [0, 0, -1, DECK], [0, 0, 0, 1]], dtype=float)
    m = to_trimesh(body)
    m.apply_transform(flip)
    m.export(a.out / "task_plate.stl")
    assert trimesh.load(a.out / "task_plate.stl").is_watertight      # (as a slicer reads it: float vertices merged)
    print(f"task_plate.stl: {m.extents[0]:.1f} x {m.extents[1]:.1f} x {m.extents[2]:.1f} mm, "
          f"{m.volume / 1e3:.0f} cm3 solid")
    if inlay is not None:
        mi = to_trimesh(inlay)
        mi.apply_transform(flip)
        mi.export(a.out / "task_plate_inlay.stl")
        assert trimesh.load(a.out / "task_plate_inlay.stl").is_watertight
        top_z = manifest()["scene"]["nist_board"]["pos"][2]
        info = dict(dictionary="DICT_4X4_50", marker_size_mm=a.marker_size,
                    note="plate: the given STL's frame (mm, top up); a marker's x along the plate's x, its up along "
                         "the plate's y. scene: nist_scene.usd's frame (m). world: the robot's (tasks.py)",
                    plate_to_scene=dict(R=R.tolist(), t_mm=t.tolist(),
                                        formula="plate_xy = R @ (scene_y, -scene_x) * 1000 + t"),
                    markers=[])
        for k, c, size in markers:
            sxy = np.linalg.solve(R, c - t) / 1e3                      # (scene y, -scene x) [m]
            scene = [-sxy[1], sxy[0], top_z]
            x_axis = np.linalg.solve(R, [1.0, 0.0])                    # the marker's x in (scene y, -scene x)
            entry = dict(id=k, size_mm=size, plate_mm=c.round(2).tolist(), scene_m=np.round(scene, 5).tolist(),
                         scene_x_axis=np.round([-x_axis[1], x_axis[0], 0.0], 5).tolist(), world_m={})
            for name, robot in ROBOTS.items():
                off = np.array([robot.board_center_x + BOARD_HALF, BOARD_HALF, -0.0116])
                entry["world_m"][name] = np.round(np.array(scene) + off, 5).tolist()
            info["markers"].append(entry)
            print(f"marker {k} ({size:g} mm) at ({c[0]:.1f}, {c[1]:.1f}) mm")
        (a.out / "markers.json").write_text(json.dumps(info, indent=1))
    for task, length in spacers.items():
        d = BOLTS[task][0]
        ring = mf.Manifold.cylinder(length, HEADS[task] / 2 - 1.5, HEADS[task] / 2 - 1.5, SEGMENTS) - \
            mf.Manifold.cylinder(length + 2, (d + 0.5) / 2, (d + 0.5) / 2, SEGMENTS).translate([0, 0, -1])
        to_trimesh(ring).export(a.out / f"bolt_spacer_{task}.stl")
    # the gear base: its frame on the plate (the simulation's pose through the fit), the M6 holes under its shafts
    e = manifest()["scene"]["gear_base"]
    rot = quat_to_mat(np.array(e["quat_wxyz"]))
    to_plate = lambda s: R @ np.array([s[1], -s[0]]) + t
    origin = to_plate(np.array(e["pos"]) * 1e3)
    axes = np.array([to_plate(rot[:, k]) - to_plate(np.zeros(3)) for k in (0, 1)])   # its x, y on the plate
    m6 = []
    for x in GEAR_SHAFTS.values():
        shaft = origin + x * axes[0]
        h = min(holes, key=lambda h: np.linalg.norm(h["c"] - shaft))
        m6.append(axes @ (h["c"] - origin))
        print(f"gear shaft at ({shaft[0]:.1f}, {shaft[1]:.1f}): the plate's {h['size'].max():.1f} mm hole "
              f"{np.linalg.norm(h['c'] - shaft):.2f} mm off")
    gb = to_trimesh(gear_base(m6, a.shaft_compensation, a.thread_clearance))
    gb.export(a.out / "gear_base.stl")
    assert trimesh.load(a.out / "gear_base.stl").is_watertight
    bar, x = None, 0.0
    for task, (d, pitch, _) in BOLTS.items():       # the threads, side by side in a bar of the deck's thickness
        w = d + 10.0
        block = mf.Manifold.cube([w, 28.0, DECK]).translate([x, -14.0, 0]) - \
            thread_void(d, pitch, DECK, a.thread_clearance).translate([x + w / 2, 0, 0])
        bar = block if bar is None else bar + block
        x += w
    to_trimesh(bar).export(a.out / "thread_coupon.stl")
    preview(a.out / "task_plate_preview.png", deck,
            [(match[k]["c"], BOLTS[k][0]) for k in BOLTS] + [(c, a.mount_counterbore) for c in mounts], markers, a,
            pocket_secs, peg_secs)
    print("wrote", a.out)


def preview(path, deck, bolts, markers, a, pockets=(), pegs=(), px=3):
    """The top as printed (black), its holes (grey; the threads at their major diameter) and the markers' white."""
    polys = deck.to_polygons()
    hi = np.max([np.max(p, 0) for p in polys], 0)
    img = Image.new("RGB", tuple((hi * px + 2).astype(int)), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    flip = lambda p: [(x * px, (hi[1] - y) * px) for x, y in p]
    area = lambda p: 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    for p in sorted(polys, key=lambda p: -abs(area(p))):           # (outlines before the holes in them)
        draw.polygon(flip(p), fill=(25, 25, 25) if area(p) > 0 else (150, 150, 150))
    for sec in pockets:             # (the sockets' pockets: dark grey, their pin holes drawn over them)
        for p in sec.to_polygons():
            draw.polygon(flip(p), fill=(85, 85, 85))
    for p in sorted(polys, key=lambda p: -abs(area(p))):
        if area(p) < 0 and pockets:
            draw.polygon(flip(p), fill=(150, 150, 150))
    for sec in pegs:                # (the peg holes: cut from the body, not the deck's section)
        for p in sec.to_polygons():
            draw.polygon(flip(p), fill=(150, 150, 150))
    for c, d in bolts:
        draw.ellipse([(c[0] - d / 2) * px, (hi[1] - c[1] - d / 2) * px, (c[0] + d / 2) * px,
                      (hi[1] - c[1] + d / 2) * px], fill=(150, 150, 150))
    for k, c, size in markers:
        for p in sorted(marker_cells(k, size).translate(c.tolist()).to_polygons(), key=lambda p: -abs(area(p))):
            draw.polygon(flip(p), fill=(250, 250, 250) if area(p) > 0 else (25, 25, 25))
    img.save(path)


if __name__ == "__main__":
    main()
