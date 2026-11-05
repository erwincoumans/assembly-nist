"""3D-printable sockets for the NIST board's eight pegs (R4..R16, P4..P16), sized as the simulation's (FDM, PLA).

python tools/print_sockets.py [--compensation 0.15] [--pin-diameter 5.8] [--out print/sockets]

Each socket is the simulation's fixture (assets/meshes: a 25 x 25 mm block with the peg's hole, 9 mm deep; R8's
Factory-style 40 mm fixture as the same 25 mm block) with its hole's exact size from the mesh, made printable:
  - the hole blind, over a floor, so that a locating pin under the socket can drop into a hole of the board (the
    peg stops on the floor, 9 mm in, as on the board under the simulation's through hole)
  - hole sizes + --compensation (FDM PLA holes print undersize; calibrate it with the coupons first)
  - rectangular holes with corner reliefs (a nozzle rounds inside corners, and a square peg would ride on them)
  - a --mouth-chamfer at the hole's mouth: printed on the bed, against the first layers' elephant's foot
Written oriented for printing (upside down: the top face on the plate, the pin up; no supports, the floor bridges the
hole), as STL per socket plus coupons: bars of 5 holes (R12 round, P8 rectangular) at compensation 0..0.4 mm, marked
by 1..5 dimples. Print the coupons, find the smallest step whose hole takes your peg as the simulation's does (it
slides in by hand without play), and rerun with that --compensation.

A whole printed board (these holes in it, the bolts threaded, the gear base): build_task_plate.py.

--keyed (print/sockets_keyed): sockets for a board printed by build_task_plate.py WITHOUT --socket-pockets, whose peg holes
are cut into its deck at the simulation's sizes + its --compensation. Under each socket, instead of the pin, a key the shape
of that hole (less --key-clearance, a chamfered tip) goes into it: the socket stands where the hole is, turned as it (a
rectangle's, up to a half turn), its top as high above the board as the simulation's fixture's (9 mm + the fixture's 0.1 to
0.4 mm lift), its hole 9 mm deep where the floor allows (--min-floor). key_test_R16.stl / key_test_P16.stl: the key at
--key-clearance - 0.15, + 0, + 0.15 under 2 mm tabs marked by 1..3 dimples; try them in the board's holes first.
"""
import argparse
import sys
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assembly_policy.sim.tasks import TASKS, load_obj   # noqa: E402

PEGS = ["R4", "R8", "R12", "R16", "P4", "P8", "P12", "P16"]
BLOCK, DEPTH = 25.0, 9.0          # mm, the simulation's socket blocks and holes
SEGMENTS = 128


def sim_hole(task):
    """The hole's size in the simulation's fixture (mm): ('round', diameter) or ('rect', width, height)."""
    v, f = load_obj(TASKS[task].fixture_asset)
    m = trimesh.Trimesh(v * 1e3, f, process=False)
    z = 0.5 * (m.bounds[0, 2] + m.bounds[1, 2])
    loops = m.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1]).discrete
    hole = min(loops, key=lambda d: np.ptp(d[:, 0]))
    w, h = np.ptp(hole[:, 0]), np.ptp(hole[:, 1])
    return ("round", round(float(w), 3)) if TASKS[task].name.startswith("R") else ("rect", round(float(w), 3),
                                                                                   round(float(h), 3))


def hole_section(kind, size, comp, relief):
    """The hole's cross-section (mm), grown by comp, with corner reliefs for a rectangle."""
    if kind == "round":
        return mf.CrossSection.circle((size[0] + comp) / 2, SEGMENTS)
    w, h = size[0] + comp, size[1] + comp
    cs = mf.CrossSection.square([w, h], center=True)
    for sx in (-1, 1):
        for sy in (-1, 1):       # a relief circle centred just inside each corner, reaching past it
            c = mf.CrossSection.circle(relief, 32).translate([sx * (w / 2 - relief * 0.3), sy * (h / 2 - relief * 0.3)])
            cs = cs + c
    return cs


def socket(kind, size, a):
    floor = a.floor
    body = mf.Manifold.cube([BLOCK, BLOCK, floor + DEPTH], center=False).translate([-BLOCK / 2, -BLOCK / 2, 0])
    hole = mf.Manifold.extrude(hole_section(kind, size, a.compensation, a.corner_relief), DEPTH + 1).translate(
        [0, 0, floor])
    body = body - hole
    if a.mouth_chamfer > 0:      # a 45-degree cone at the mouth: the hole's section, grown by the chamfer at the top
        top = floor + DEPTH
        c = a.mouth_chamfer
        dims = [size[0] + a.compensation] * 2 if kind == "round" else [s + a.compensation for s in size]
        scale = [(d + 2 * c) / d for d in dims]
        cone = mf.Manifold.extrude(hole_section(kind, size, a.compensation, a.corner_relief), c + 0.01,
                                   scale_top=scale).translate([0, 0, top - c])
        body = body - cone
    if a.pin_diameter > 0:       # the locating pin under the floor, its tip chamfered
        r = a.pin_diameter / 2
        pin = mf.Manifold.cylinder(a.pin_length, r, r, SEGMENTS).translate([0, 0, -a.pin_length])
        tip = mf.Manifold.cylinder(0.5, r - 0.4, r, SEGMENTS).translate([0, 0, -a.pin_length - 0.5])
        body = body + pin + tip
    return body


def key_section(kind, size, a, clearance):
    """The key: the board's hole (the simulation's size + --plate-compensation) less clearance, corners rounded 0.4 mm."""
    if kind == "round":
        return mf.CrossSection.circle((size[0] + a.plate_compensation - clearance) / 2, SEGMENTS)
    w, h = (s + a.plate_compensation - clearance for s in size)
    return mf.CrossSection.square([w, h], center=True).offset(-0.4, mf.JoinType.Round).offset(0.4, mf.JoinType.Round)


def key(kind, size, a, clearance, length):
    """The key below z = 0 (into the board's hole), its last 0.5 mm chamfered by 0.4."""
    sec = key_section(kind, size, a, clearance)
    lo, hi = np.array(sec.bounds()[:2]), np.array(sec.bounds()[2:])
    span = hi - lo
    small = sec.scale(((span[0] - 0.8) / span[0], (span[1] - 0.8) / span[1]))
    body = mf.Manifold.extrude(sec, length - 0.5 + 0.01).translate([0, 0, -length + 0.5])
    tip = mf.Manifold.extrude(small, 0.5 + 0.01, scale_top=(span[0] / (span[0] - 0.8), span[1] / (span[1] - 0.8)))
    return body + tip.translate([0, 0, -length])


def sim_lift(task):
    """How far above its board's top the simulation's fixture stands (its underside, mm)."""
    from assembly_policy.sim.robot import quat_to_mat
    from assembly_policy.sim.tasks import manifest
    sc = manifest()["scene"]
    e = sc[TASKS[task].fixture_scene]
    v, _ = load_obj(TASKS[task].fixture_asset)
    z = (v @ quat_to_mat(np.array(e["quat_wxyz"])).T)[:, 2] + e["pos"][2]
    return float((z.min() - sc["nist_board"]["pos"][2]) * 1e3)


def keyed_socket(kind, size, lift, a):
    """The socket for a board with the peg holes in its deck: block on the board (z = 0) up to 9 mm + lift, its hole down to
    max(lift, --min-floor), the key under it."""
    top = DEPTH + lift
    floor = max(lift, a.min_floor)
    body = mf.Manifold.cube([BLOCK, BLOCK, top]).translate([-BLOCK / 2, -BLOCK / 2, 0])
    body = body - mf.Manifold.extrude(hole_section(kind, size, a.compensation, a.corner_relief), top).translate([0, 0, floor])
    if a.mouth_chamfer > 0:
        c = a.mouth_chamfer
        dims = [size[0] + a.compensation] * 2 if kind == "round" else [s + a.compensation for s in size]
        cone = mf.Manifold.extrude(hole_section(kind, size, a.compensation, a.corner_relief), c + 0.01,
                                   scale_top=[(d + 2 * c) / d for d in dims]).translate([0, 0, top - c])
        body = body - cone
    return body + key(kind, size, a, a.key_clearance, a.key_length).translate([0, 0, 0.01]), top, floor


def key_test(kind, size, a):
    """Three 25 mm tabs (2 mm) with the key at --key-clearance - 0.15, + 0, + 0.15, marked by 1..3 dimples."""
    out = None
    for k, dc in enumerate((-0.15, 0.0, 0.15)):
        tab = mf.Manifold.cube([BLOCK, BLOCK, 2.0]).translate([-BLOCK / 2, -BLOCK / 2, 0])
        tab = tab + key(kind, size, a, a.key_clearance + dc, 5.0).translate([0, 0, 0.01])
        for j in range(k + 1):
            tab = tab - mf.Manifold.sphere(0.8, 16).translate([-BLOCK / 2 + 3.0 + j * 2.4, BLOCK / 2 - 3.0, 2.0])
        tab = tab.translate([k * (BLOCK + 5.0), 0, 0])
        out = tab if out is None else out + tab
    return out


def coupon(kind, size, a, steps=(0.0, 0.1, 0.2, 0.3, 0.4)):
    """A bar of holes at compensations `steps`, step k marked by k + 1 dimples beside its hole (6 mm deep)."""
    pitch, height = max(size) + 7.0, 6.0
    n = len(steps)
    bar = mf.Manifold.cube([pitch * n, max(size) + 12.0, height]).translate([-pitch / 2, -(max(size) + 12.0) / 2, 0])
    for k, c in enumerate(steps):
        bar = bar - mf.Manifold.extrude(hole_section(kind, size, c, a.corner_relief), height + 1).translate(
            [k * pitch, 0, -0.5])
        for j in range(k + 1):
            dimple = mf.Manifold.sphere(0.6, 16).translate([k * pitch - (k * 1.6) / 2 + j * 1.6,
                                                           (max(size) + 12.0) / 2 - 2.0, height])
            bar = bar - dimple
    return bar


def to_trimesh(m):
    mesh = m.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties)[:, :3], np.asarray(mesh.tri_verts), process=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compensation", type=float, default=0.15, help="mm added to hole diameters and widths (FDM)")
    ap.add_argument("--pin-diameter", type=float, default=5.8, help="mm; the board hole's diameter less ~0.2 (0: none)")
    ap.add_argument("--pin-length", type=float, default=4.0, help="mm, under the socket")
    ap.add_argument("--floor", type=float, default=2.0, help="mm under the hole")
    ap.add_argument("--mouth-chamfer", type=float, default=0.2, help="mm at the hole's mouth (printed on the bed)")
    ap.add_argument("--corner-relief", type=float, default=0.6, help="mm radius at a rectangular hole's corners")
    ap.add_argument("--keyed", action="store_true", help="keyed sockets for a board with the peg holes in its deck")
    ap.add_argument("--plate-compensation", type=float, default=0.15, help="mm, the board's (build_task_plate.py)")
    ap.add_argument("--key-clearance", type=float, default=0.3, help="mm the key is smaller than the board's hole")
    ap.add_argument("--key-length", type=float, default=6.0, help="mm, into the board's 9 mm hole")
    ap.add_argument("--min-floor", type=float, default=0.4, help="mm, the thinnest floor under a keyed socket's hole")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    a.out = a.out or ROOT / ("print/sockets_keyed" if a.keyed else "print/sockets")
    if a.keyed:
        return main_keyed(a)
    a.out.mkdir(parents=True, exist_ok=True)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])            # upside down: the top face on the plate
    print(f"{'peg':5s} {'simulation hole mm':22s} {'printed (nominal) mm':22s} peg mm")
    for t in PEGS:
        kind, *size = sim_hole(t)
        if t == "R8":                                   # (its 40 mm fixture's 9 mm hole, in a 25 mm block)
            size = [size[0]]
        m = to_trimesh(socket(kind, size, a))
        m.apply_transform(flip)
        m.apply_translation([0, 0, -m.bounds[0, 2]])
        assert m.is_watertight, t
        m.export(a.out / f"socket_{t}.stl")
        pv, _ = load_obj(TASKS[t].part_asset)
        peg = np.round(np.ptp(pv[:, :2], axis=0) * 1e3, 2)
        print(f"{t:5s} {kind + ' ' + ' x '.join(f'{s:.2f}' for s in size):22s} "
              f"{' x '.join(f'{s + a.compensation:.2f}' for s in size):22s} {' x '.join(map(str, peg))}")
    for name, task in (("round_12mm", "R12"), ("rect_8x7mm", "P8")):
        kind, *size = sim_hole(task)
        m = to_trimesh(coupon(kind, size, a))
        m.apply_transform(flip)
        m.apply_translation([0, 0, -m.bounds[0, 2]])
        m.export(a.out / f"coupon_{name}.stl")
    print("wrote", a.out)


def main_keyed(a):
    a.out.mkdir(parents=True, exist_ok=True)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])            # upside down: the top face on the plate, the key up
    print(f"{'peg':5s} {'socket hole mm':16s} {'key mm':16s} top mm (sim)  peg stops at mm (sim)")
    for t in PEGS:
        kind, *size = sim_hole(t)
        if t == "R8":
            size = [size[0]]
        lift = sim_lift(t)
        body, top, floor = keyed_socket(kind, size, lift, a)
        m = to_trimesh(body)
        m.apply_transform(flip)
        m.apply_translation([0, 0, -m.bounds[0, 2]])
        assert m.is_watertight, t
        m.export(a.out / f"socket_keyed_{t}.stl")
        ks = [s + a.plate_compensation - a.key_clearance for s in size]
        print(f"{t:5s} {' x '.join(f'{s + a.compensation:.2f}' for s in size):16s} {' x '.join(f'{s:.2f}' for s in ks):16s} "
              f"{top:5.2f} ({DEPTH + lift:.2f})  {floor:.2f} ({lift:.2f})")
    for t in ("R16", "P16"):
        kind, *size = sim_hole(t)
        m = to_trimesh(key_test(kind, size, a))
        m.apply_transform(flip)                         # the tab on the plate, the key up
        m.apply_translation([0, 0, -m.bounds[0, 2]])
        assert m.is_watertight, t
        m.export(a.out / f"key_test_{t}.stl")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
