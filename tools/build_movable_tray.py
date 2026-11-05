"""The movable kitting tray (assembly_policy/sim/movable_tray.py's layout), 3D-printable (FDM, PLA), with ArUco markers 40-43.

python tools/build_movable_tray.py [--compensation 0.15] [--shaft-compensation -0.1] [--out print/movable_tray]

Printed top up (the pin on top; no supports):
  - a block movable_tray.HEIGHT tall (18 mm), its corners rounded, its underside flat: it stands on the table or on the board
  - R16's pocket round, P16's rectangular, movable_tray.POCKET_DEPTH deep at the pegs' sizes + 2 x POCKET_CLEARANCE +
    --compensation, a --mouth-chamfer, and P16's --corner-relief (as build_kit_tray.py)
  - the gear's pin as the board's gear shafts (9.5 mm + --shaft-compensation, for the gear's 10 mm bore), PIN_HEIGHT tall
  - four ArUco markers (DICT_4X4_50 ids 40-43, MARKER_SIZE), their white inlaid --inlay-depth into the top as a second body for a
    second filament (movable_tray_inlay.stl; movable_tray.stl then has the pockets). Print the tray in black (or a dark colour)
    and the inlay in white
  - movable_tray.json: its markers and slots in the tray's frame (mm; the centre of its top, x from the gear towards the pegs)
  - movable_tray_preview.png: the top (black), pockets and pin (grey), the gear's rim, the markers' white
"""
import argparse
import json
import sys
from pathlib import Path

import manifold3d as mf
import trimesh
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from assembly_policy.sim import movable_tray as mt   # noqa: E402
from build_kit_tray import pin, pocket, rounded_rect   # noqa: E402
import build_task_plate   # noqa: E402
from build_task_plate import marker_cells   # noqa: E402


def aruco_bits(marker_id):
    """A DICT_4X4_50 marker's 16 bits (row by row, 1 = white) from OpenCV, in build_task_plate's ARUCO_4X4_50 format."""
    import cv2
    image = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), marker_id, 6)
    return "".join("1" if image[1 + i, 1 + j] > 127 else "0" for i in range(4) for j in range(4))


# build_task_plate's table has the board's ids 0-7 only: the rest from OpenCV, which must reproduce those first
assert all(aruco_bits(k) == bits for k, bits in enumerate(build_task_plate.ARUCO_4X4_50)), "OpenCV's DICT_4X4_50 differs"
build_task_plate.ARUCO_4X4_50[len(build_task_plate.ARUCO_4X4_50):] = [aruco_bits(k) for k in range(len(build_task_plate.ARUCO_4X4_50), 50)]
from print_sockets import to_trimesh   # noqa: E402

mm = lambda xy: [1e3 * xy[0], 1e3 * xy[1]]


def round_pocket(r, depth, top, chamfer):
    """A round peg's pocket (mm): radius r from top - depth up to the top, widened by `chamfer` in its top `chamfer` mm."""
    body = mf.Manifold.cylinder(depth + 1.0, r, r, 128).translate([0, 0, top - depth])
    if chamfer > 0:
        body = body + mf.Manifold.cylinder(chamfer, r, r + chamfer, 128).translate([0, 0, top - chamfer]) \
            + mf.Manifold.cylinder(1.0, r + chamfer, r + chamfer, 128).translate([0, 0, top])
    return body


def build(a):
    top = mt.HEIGHT * 1e3
    block = mf.Manifold.extrude(rounded_rect(mt.LENGTH * 1e3, mt.WIDTH * 1e3, a.corner_radius), top)
    for t, xy in mt.SLOTS.items():
        if t in mt.PEG_HALF:
            hx, hy = (1e3 * v + a.compensation / 2 for v in mt.pocket_half(t))
            if t in mt.ROUND_POCKETS:
                hole = round_pocket(hx, mt.POCKET_DEPTH * 1e3, top, a.mouth_chamfer)
            else:
                hole = pocket(hx, hy, mt.POCKET_DEPTH * 1e3, top, a.mouth_chamfer, a.corner_relief)
            block = block - hole.translate(mm(xy) + [0])
        else:
            block = block + pin(mt.PIN_R * 1e3 + a.shaft_compensation / 2, mt.PIN_HEIGHT * 1e3, a.pin_chamfer, top) \
                .translate(mm(xy) + [0])
    inlay = None
    for k, xy in mt.MARKERS.items():
        white = mf.Manifold.extrude(marker_cells(k, mt.MARKER_SIZE * 1e3).translate(mm(xy)), a.inlay_depth) \
            .translate([0, 0, top - a.inlay_depth])
        inlay = white if inlay is None else inlay + white
    return block - inlay, inlay, top


def preview(path, a, px=4):
    L, W = mt.LENGTH * 1e3, mt.WIDTH * 1e3
    img = Image.new("RGB", (int(L * px) + 2, int(W * px) + 2), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    to = lambda x, y: ((x + L / 2) * px, (W / 2 - y) * px)

    def area(p):
        return 0.5 * sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p)))
    for p in rounded_rect(L, W, a.corner_radius).to_polygons():
        draw.polygon([to(*v) for v in p], fill=(25, 25, 25))
    for t, (x, y) in mt.SLOTS.items():
        x, y = 1e3 * x, 1e3 * y
        if t in mt.PEG_HALF:
            hx, hy = (1e3 * v for v in mt.pocket_half(t))
            if t in mt.ROUND_POCKETS:
                draw.ellipse([to(x - hx, y + hx), to(x + hx, y - hx)], fill=(150, 150, 150))
            else:
                draw.rectangle([to(x - hx, y + hy), to(x + hx, y - hy)], fill=(150, 150, 150))
        else:
            r = 1e3 * mt.GEAR_TIP_R[t]
            draw.ellipse([to(x - r, y + r), to(x + r, y - r)], outline=(110, 110, 110), width=2)
            r = 1e3 * mt.PIN_R
            draw.ellipse([to(x - r, y + r), to(x + r, y - r)], fill=(150, 150, 150))
        draw.text(to(x - 6, y - (14 if t in mt.PEG_HALF else 4)), t, fill=(200, 200, 200))
    for k, (x, y) in mt.MARKERS.items():
        polys = marker_cells(k, mt.MARKER_SIZE * 1e3).translate([1e3 * x, 1e3 * y]).to_polygons()
        for p in sorted(polys, key=lambda p: -abs(area(p))):
            draw.polygon([to(*v) for v in p], fill=(250, 250, 250) if area(p) > 0 else (25, 25, 25))
    img.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compensation", type=float, default=0.15, help="mm added to the pockets (FDM PLA prints them small)")
    ap.add_argument("--shaft-compensation", type=float, default=-0.1, help="mm added to the pin's diameter")
    ap.add_argument("--mouth-chamfer", type=float, default=1.0, help="mm at the pockets' mouths")
    ap.add_argument("--corner-relief", type=float, default=0.6, help="mm radius at a pocket's corners")
    ap.add_argument("--pin-chamfer", type=float, default=1.0, help="mm at the pin's top")
    ap.add_argument("--corner-radius", type=float, default=6.0, help="mm, the tray's corners")
    ap.add_argument("--inlay-depth", type=float, default=1.0, help="mm, the markers' white")
    ap.add_argument("--out", type=Path, default=ROOT / "print/movable_tray")
    a = ap.parse_args()
    problems = mt.check_layout()
    if problems:
        raise SystemExit("layout: " + "; ".join(problems))
    a.out.mkdir(parents=True, exist_ok=True)
    block, inlay, top = build(a)
    to_trimesh(block).export(a.out / "movable_tray.stl")
    to_trimesh(inlay).export(a.out / "movable_tray_inlay.stl")
    for name in ("movable_tray.stl", "movable_tray_inlay.stl"):
        assert trimesh.load(a.out / name).is_watertight, name
    preview(a.out / "movable_tray_preview.png", a)
    slots = []
    for t, xy in mt.SLOTS.items():
        entry = dict(task=t, tray_mm=mm(xy))
        if t in mt.PEG_HALF:
            hx, hy = mt.pocket_half(t)
            if t in mt.ROUND_POCKETS:
                entry["round_pocket_mm"] = [round(2e3 * hx + a.compensation, 3), mt.POCKET_DEPTH * 1e3]   # diameter, depth
            else:
                entry["pocket_mm"] = [round(2e3 * hx + a.compensation, 3), round(2e3 * hy + a.compensation, 3), mt.POCKET_DEPTH * 1e3]
        else:
            entry["pin_mm"] = [round(2e3 * mt.PIN_R + a.shaft_compensation, 3), mt.PIN_HEIGHT * 1e3]
        slots.append(entry)
    meta = dict(dictionary="DICT_4X4_50", marker_size_mm=mt.MARKER_SIZE * 1e3, size_mm=[mt.LENGTH * 1e3, mt.WIDTH * 1e3, top],
                note="tray frame: the centre of its top (mm), x from the gear towards the pegs, z up",
                markers=[dict(id=k, tray_mm=mm(xy)) for k, xy in mt.MARKERS.items()], slots=slots)
    (a.out / "movable_tray.json").write_text(json.dumps(meta, indent=1))
    # the tray as a tracked part for the real cell's follower (a parts.json entry, metamorphysics' piper_part_tracking): its meshes in
    # metres in the tray's frame with the origin at the centre of its underside (TrayPose: x, y, yaw, base_z = that frame's z), and its
    # markers' corners (top-left, top-right, bottom-right, bottom-left as seen from above: x right, y up, as build_task_plate draws them)
    for name, body, rgb in (("body", block, [0.03, 0.03, 0.035]), ("inlay", inlay, [0.97, 0.97, 0.97])):
        m = to_trimesh(body)
        m.apply_scale(1e-3)
        m.export(a.out / f"movable_tray_{name}.obj")
    h, top_m = mt.MARKER_SIZE / 2, mt.HEIGHT
    part = dict(name="movable_tray", static=True,
                note="the movable kitting tray (assembly-nist sim/movable_tray.py): frame at the centre of its underside, x along its "
                     "length (from the gear's pin towards the pegs), z up; tracked from its four ArUco markers",
                files={"black": dict(mesh="movable_tray_body.obj", rgb=[0.03, 0.03, 0.035]),
                       "white": dict(mesh="movable_tray_inlay.obj", rgb=[0.97, 0.97, 0.97])},
                markers=[dict(id=k, size_m=mt.MARKER_SIZE, normal=[0.0, 0.0, 1.0], surface="planar",
                              corners_m=[[x - h, y + h, top_m], [x + h, y + h, top_m], [x + h, y - h, top_m], [x - h, y - h, top_m]])
                         for k, (x, y) in mt.MARKERS.items()],
                bounds_mm=[[-mt.LENGTH * 500, -mt.WIDTH * 500, 0.0], [mt.LENGTH * 500, mt.WIDTH * 500, (mt.HEIGHT + mt.PIN_HEIGHT) * 1e3]])
    (a.out / "movable_tray_part.json").write_text(json.dumps(part, indent=1))
    print(f"movable tray: {mt.LENGTH * 1e3:.0f} x {mt.WIDTH * 1e3:.0f} x {top:.0f} mm (+ {mt.PIN_HEIGHT * 1e3:.0f} mm pin), "
          f"volume {block.volume() / 1e3:.0f} cm3, markers {list(mt.MARKERS)}, slots {list(mt.SLOTS)}; wrote {a.out}")


if __name__ == "__main__":
    main()
