"""The kitting trays (assembly_policy/sim/kit_tray.py's layout), 3D-printable (FDM, PLA), with ArUco markers.

python tools/build_kit_tray.py [--compensation 0.15] [--shaft-compensation -0.1] [--out print/kit_tray]

Per tray (pegs, gears), printed top up (the pins on top; no supports):
  - a block as tall as the tray's top above the table (kit_tray.TOP_Z + the board's 20 mm feet: 44 mm), its corners
    rounded
  - pegs: square pockets kit_tray.POCKET_DEPTH deep at the pegs' sizes + 2 x kit_tray.POCKET_CLEARANCE +
    --compensation (FDM holes print small), a --mouth-chamfer at the top so a peg put back slides in, and a
    --corner-relief (a rectangular peg's sharp corners)
  - gears: pins as the board's gear shafts (9.5 mm + --shaft-compensation, for the gears' 10 mm bores), PIN_HEIGHT
    tall with a --pin-chamfer
  - two ArUco markers (DICT_4X4_50, the board's dictionary: ids 4, 5 on the pegs' tray, 6, 7 on the gears'), their white
    inlaid --inlay-depth into the top as a second body for a second filament (kit_tray_<name>_inlay.stl;
    kit_tray_<name>.stl then has the pockets)
  - kit_tray.json: per tray its markers and slots in the tray's frame (mm; the centre of its top, x along its length
    and the markers' x, y their up) and in the simulation's world (m), and each part's pose in its slot
  - kit_tray_<name>_preview.png: the top (black), pockets and pins (grey), the markers' white
"""
import argparse
import json
import sys
from pathlib import Path

import manifold3d as mf
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from assembly_policy.sim import kit_tray as kt   # noqa: E402
from build_task_plate import marker_cells   # noqa: E402
from print_sockets import SEGMENTS, to_trimesh   # noqa: E402

FEET = 20.0                     # mm: the board's standoffs, the simulation's table plane above the real table


def rounded_rect(length, width, r):
    return mf.CrossSection.square([length - 2 * r, width - 2 * r], center=True).offset(r, mf.JoinType.Round,
                                                                                       circular_segments=64)


def pocket(hx, hy, depth, top, chamfer, relief):
    """A peg's pocket (mm): its section 2hx x 2hy with relief circles at the corners, from top - depth up to the top,
    widened by `chamfer` in its top `chamfer` mm."""
    sec = mf.CrossSection.square([2 * hx, 2 * hy], center=True)
    if relief > 0:
        for sx in (-1, 1):
            for sy in (-1, 1):
                sec = sec + mf.CrossSection.circle(relief, 32).translate([sx * (hx - 0.3 * relief),
                                                                          sy * (hy - 0.3 * relief)])
    body = mf.Manifold.extrude(sec, depth + 1.0).translate([0, 0, top - depth])
    if chamfer > 0:
        scale = ((hx + chamfer) / hx, (hy + chamfer) / hy)
        mouth = mf.Manifold.extrude(sec, chamfer, scale_top=scale).translate([0, 0, top - chamfer])
        body = body + mouth + mf.Manifold.extrude(sec.scale(scale), 1.0).translate([0, 0, top])
    return body


def pin(r, height, chamfer, top):
    body = mf.Manifold.cylinder(height - chamfer + 0.5, r, r, SEGMENTS).translate([0, 0, top - 0.5])
    return body + mf.Manifold.cylinder(chamfer, r, r - chamfer, SEGMENTS).translate([0, 0, top + height - chamfer])


def build(tray, a):
    top = (kt.TOP_Z * 1e3) + FEET
    mm = lambda xy: [1e3 * xy[0], 1e3 * xy[1]]
    block = mf.Manifold.extrude(rounded_rect(tray.length * 1e3, tray.width * 1e3, a.corner_radius), top)
    voids = []
    for t, xy in tray.slots.items():
        if t in kt.PEG_HALF:
            hx, hy = (1e3 * v + a.compensation / 2 for v in kt.pocket_half(t))
            voids.append(pocket(hx, hy, kt.POCKET_DEPTH * 1e3, top, a.mouth_chamfer, a.corner_relief)
                         .translate(mm(xy) + [0]))
        else:
            block = block + pin(kt.PIN_R * 1e3 + a.shaft_compensation / 2, kt.PIN_HEIGHT * 1e3, a.pin_chamfer, top) \
                .translate(mm(xy) + [0])
    inlay = None
    for k, xy in tray.markers.items():
        white = mf.Manifold.extrude(marker_cells(k, kt.MARKER_SIZE * 1e3).translate(mm(xy)), a.inlay_depth) \
            .translate([0, 0, top - a.inlay_depth])
        inlay = white if inlay is None else inlay + white
    for v in voids:
        block = block - v
    if inlay is not None:
        block = block - inlay
    return block, inlay, top


def info(tray, a, top):
    def world(xy, z=kt.TOP_Z):
        return [round(float(v), 5) for v in tray.to_world(xy, z)]
    out = dict(height_mm=top, length_mm=tray.length * 1e3, width_mm=tray.width * 1e3,
               world_centre_m=world((0.0, 0.0)), world_yaw_deg=float(np.degrees(tray.yaw)),
               markers=[dict(id=k, tray_mm=[1e3 * xy[0], 1e3 * xy[1]], world_m=world(xy)) for k, xy in
                        tray.markers.items()],
               slots=[])
    for t, xy in tray.slots.items():
        pos, quat = kt.slot_pose(t)
        entry = dict(task=t, tray_mm=[1e3 * xy[0], 1e3 * xy[1]], part_pos_world_m=[round(float(v), 5) for v in pos],
                     part_quat_wxyz=[round(float(v), 6) for v in quat])
        if t in kt.PEG_HALF:
            hx, hy = kt.pocket_half(t)
            entry["pocket_mm"] = [round(2e3 * hx + a.compensation, 3), round(2e3 * hy + a.compensation, 3),
                                  kt.POCKET_DEPTH * 1e3]
        else:
            entry["pin_mm"] = [round(2e3 * kt.PIN_R + a.shaft_compensation, 3), kt.PIN_HEIGHT * 1e3]
        out["slots"].append(entry)
    return out


def preview(path, tray, a, px=4):
    L, W = tray.length * 1e3, tray.width * 1e3
    img = Image.new("RGB", (int(L * px) + 2, int(W * px) + 2), (235, 235, 235))
    draw = ImageDraw.Draw(img)
    to = lambda x, y: ((x + L / 2) * px, (W / 2 - y) * px)
    area = lambda p: 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    for p in rounded_rect(L, W, a.corner_radius).to_polygons():
        draw.polygon([to(*v) for v in p], fill=(25, 25, 25))
    for t, (x, y) in tray.slots.items():
        x, y = 1e3 * x, 1e3 * y
        if t in kt.PEG_HALF:
            hx, hy = (1e3 * v for v in kt.pocket_half(t))
            draw.rectangle([to(x - hx, y + hy), to(x + hx, y - hy)], fill=(150, 150, 150))
        else:
            r = 1e3 * kt.GEAR_TIP_R[t]
            draw.ellipse([to(x - r, y + r), to(x + r, y - r)], outline=(110, 110, 110), width=2)
            r = 1e3 * kt.PIN_R
            draw.ellipse([to(x - r, y + r), to(x + r, y - r)], fill=(150, 150, 150))
        draw.text(to(x - 6, y - (14 if t in kt.PEG_HALF else 4)), t, fill=(200, 200, 200))
    for k, (x, y) in tray.markers.items():
        for p in sorted(marker_cells(k, kt.MARKER_SIZE * 1e3).translate([1e3 * x, 1e3 * y]).to_polygons(),
                        key=lambda p: -abs(area(p))):
            draw.polygon([to(*v) for v in p], fill=(250, 250, 250) if area(p) > 0 else (25, 25, 25))
    img.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compensation", type=float, default=0.15, help="mm added to the pockets (FDM PLA prints them small)")
    ap.add_argument("--shaft-compensation", type=float, default=-0.1, help="mm added to the pins' diameter")
    ap.add_argument("--mouth-chamfer", type=float, default=1.0, help="mm at the pockets' mouths")
    ap.add_argument("--corner-relief", type=float, default=0.6, help="mm radius at a pocket's corners")
    ap.add_argument("--pin-chamfer", type=float, default=1.0, help="mm at the pins' tops")
    ap.add_argument("--corner-radius", type=float, default=6.0, help="mm, the trays' corners")
    ap.add_argument("--inlay-depth", type=float, default=1.0, help="mm, the markers' white")
    ap.add_argument("--out", type=Path, default=ROOT / "print/kit_tray")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = dict(dictionary="DICT_4X4_50", marker_size_mm=kt.MARKER_SIZE * 1e3,
                note="tray: the centre of its top (mm), x along its length (the markers' x), y their up, z up; world: "
                     "the simulation's Piper world (m; tasks.py), the table plane 20 mm above the real table",
                trays={})
    for tray in kt.TRAYS:
        block, inlay, top = build(tray, a)
        to_trimesh(block).export(a.out / f"kit_tray_{tray.name}.stl")
        if inlay is not None:
            to_trimesh(inlay).export(a.out / f"kit_tray_{tray.name}_inlay.stl")
        preview(a.out / f"kit_tray_{tray.name}_preview.png", tray, a)
        meta["trays"][tray.name] = info(tray, a, top)
        print(f"{tray.name}: {1e3 * tray.length:.0f} x {1e3 * tray.width:.0f} x {top:.0f} mm, "
              f"volume {block.volume() / 1e3:.0f} cm3, markers {list(tray.markers)}, slots {list(tray.slots)}")
    (a.out / "kit_tray.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
