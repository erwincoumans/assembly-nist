"""Setup drawings for the AgileX Piper and the printed NIST task plate on one table (a PDF): top and side views with the
main distances, a 3D view, and a 1:1 template for placing the Piper's base against the plate.

python tools/setup_drawings.py [--plate print/task_plate] [--out print/setup]

The geometry is the simulation's, from the real sources: the plate's outline, holes and fit to the simulated board
(tools/build_task_plate.py: task_plate_top.npz, markers.json, the given plate's STL), the Piper's model (its base
link's footprint, the arm at its home posture) and its pedestal (robot_spec.py). The real setup has the plate on its
feet on the table and the pedestal under the Piper's base: the base's mounting face is base_height + (feet + deck) -
the board's height in the simulation above the table, so that it is as high above the plate's top as in the
simulation. Pages are A4 landscape at 300 dpi; the template's page prints at 1:1 at "actual size" (a 100 mm bar on
it checks the scale).
"""
import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("ASSEMBLENIST_ROBOT", "piper")
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from assembly_policy.sim.robot import HOME_Q, Indices  # noqa: E402
from assembly_policy.sim.robot_spec import ROBOT  # noqa: E402
from assembly_policy.sim.scene import build_xml  # noqa: E402
from assembly_policy.sim.tasks import BOARD_TOP_WORLD_Z, SCENE_TO_WORLD, TASKS, manifest  # noqa: E402
from build_task_plate import BOLTS, PEGS, place_mounts, plate_holes, post_positions  # noqa: E402

DPI = 300
A4 = (297.0, 210.0)
INK, GREY, LIGHT, ACCENT, RED = (20, 20, 24), (120, 124, 130), (200, 203, 208), (32, 92, 168), (196, 48, 40)
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")


def font(size_mm, bold=False):
    px = int(size_mm * DPI / 25.4)
    for name in (("DejaVuSans-Bold.ttf",) if bold else ("DejaVuSans.ttf",)) + ("DejaVuSans.ttf",):
        try:
            return ImageFont.truetype(str(FONT_DIR / name), px)
        except OSError:
            continue
    return ImageFont.load_default()


class Sheet:
    """An A4 landscape page drawn in mm: model mm -> paper mm by scale and an offset (paper origin bottom left)."""

    def __init__(self, scale=1.0, origin=(0.0, 0.0)):
        self.w, self.h = (int(round(s * DPI / 25.4)) for s in A4)
        self.img = Image.new("RGB", (self.w, self.h), (255, 255, 255))
        self.d = ImageDraw.Draw(self.img)
        self.scale, self.origin = scale, np.asarray(origin, float)

    def px(self, p, paper=False):
        p = np.asarray(p, float)
        q = p if paper else self.origin + p * self.scale
        return (q[0] * DPI / 25.4, (A4[1] - q[1]) * DPI / 25.4)

    def w_px(self, mm):
        return max(1, int(round(mm * DPI / 25.4)))

    def line(self, a, b, colour=INK, width=0.35, paper=False, dash=None):
        if dash:
            a, b = np.asarray(a, float), np.asarray(b, float)
            n = np.linalg.norm(b - a) * (1 if paper else self.scale)
            k, on = 0.0, True
            while k < n:
                k2 = min(n, k + dash[0 if on else 1])
                if on:
                    self.line(a + (b - a) * k / n, a + (b - a) * k2 / n, colour, width, paper)
                k, on = k2, not on
            return
        self.d.line([self.px(a, paper), self.px(b, paper)], fill=colour, width=self.w_px(width))

    def poly(self, pts, outline=INK, fill=None, width=0.35, paper=False):
        q = [self.px(p, paper) for p in pts]
        self.d.polygon(q, fill=fill)
        if outline is not None:
            self.d.line(q + [q[0]], fill=outline, width=self.w_px(width), joint="curve")

    def circle(self, c, r, outline=INK, fill=None, width=0.25, paper=False):
        (x, y), rr = self.px(c, paper), r * (1 if paper else self.scale) * DPI / 25.4
        self.d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=outline, fill=fill, width=self.w_px(width))

    def text(self, p, s, size=3.0, colour=INK, anchor="mm", bold=False, paper=False):
        self.d.text(self.px(p, paper), s, font=font(size, bold), fill=colour, anchor=anchor)

    def arrow(self, a, b, colour=INK, width=0.3, paper=False, head=2.0):
        """A line a -> b with a head at b (head in paper mm)."""
        self.line(a, b, colour, width, paper)
        pa, pb = np.array(self.px(a, paper)), np.array(self.px(b, paper))
        v = pa - pb
        if np.linalg.norm(v) < 1e-6:
            return
        v = v / np.linalg.norm(v) * head * DPI / 25.4
        n = np.array([-v[1], v[0]]) * 0.35
        self.d.polygon([tuple(pb), tuple(pb + v + n), tuple(pb + v - n)], fill=colour)

    def dim(self, a, b, offset, label, colour=ACCENT, size=3.0, paper=False):
        """A dimension between model points a and b, its line offset by `offset` (model mm, perpendicular)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]]) * offset
        a2, b2 = a + n, b + n
        s = 1 if paper else self.scale
        ext = np.sign(offset) * np.array([-u[1], u[0]]) * (1.5 / s)
        self.line(a, a2 + ext, colour, 0.18, paper)
        self.line(b, b2 + ext, colour, 0.18, paper)
        mid = (a2 + b2) / 2
        self.arrow(mid, a2, colour, 0.25, paper)
        self.arrow(mid, b2, colour, 0.25, paper)
        side = np.sign(offset) if offset else 1
        self.text(mid + np.array([-u[1], u[0]]) * side * (2.6 / s), label, size, colour)

    def title(self, s, sub=""):
        self.text((12, A4[1] - 12), s, 5.0, INK, "ls", True, True)
        if sub:
            self.text((12, A4[1] - 18), sub, 2.8, GREY, "ls", False, True)


def geometry(plate_dir, plate_stl):
    """Everything in the robot's frame (mm; x forward from the base's axis, y left, z up from the table)."""
    z = np.load(plate_dir / "task_plate_top.npz")
    R, t, deck = z["R"], z["t"], float(z["deck"])
    sc = manifest()["scene"]
    feet = 20.0

    def world(p):               # plate mm -> robot frame mm (xy)
        w = (np.asarray(p, float) - t) @ R
        return np.c_[-w[..., 1], w[..., 0]] + SCENE_TO_WORLD[:2] * 1000 if np.ndim(p) > 1 else \
            np.array([-w[1], w[0]]) + SCENE_TO_WORLD[:2] * 1000

    outline, holes = plate_holes(plate_stl)
    plate_top = deck + feet                                   # the plate's top above the table
    lift = plate_top - BOARD_TOP_WORLD_Z * 1000               # simulation z -> table z
    m = mujoco.MjModel.from_xml_string(build_xml("R16", visual=True))
    d = mujoco.MjData(m)
    ix = Indices(m)
    d.qpos[ix.arm_qpos] = HOME_Q
    d.qpos[ix.finger_qpos] = ROBOT.finger_open
    mujoco.mj_kinematics(m, d)
    base = m.body("link0").id
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == base and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            pts.append(v @ Rg.reshape(3, 3).T + m.geom_pos[g])
    v = np.vstack(pts) * 1000
    foot = v[v[:, 2] < v[:, 2].min() + 5.0][:, :2]
    foot = foot[ConvexHull(foot).vertices]
    g = m.geom("pedestal").id
    ped_c, ped_h = m.geom_pos[g][:2] * 1000, m.geom_size[g][:2] * 1000
    chain = ["link0", "link1", "link2", "link3", "link4", "link5", "link6", "hand"]
    joints = np.array([d.xpos[m.body(n).id] for n in chain] + [d.site_xpos[ix.tcp_site]]) * 1000 + [0, 0, lift]
    x_edge = world(np.array([[0, outline[:, 1].max()], [outline[:, 0].max(), outline[:, 1].max()]]))[:, 0].mean()
    tasks = {}
    from build_task_plate import fit_plate
    _, _, match, _ = fit_plate(holes)
    for name, h in match.items():
        tasks[name] = world(h["c"])
    for name in ("Gs", "Gm", "Gl", "BNC", "DSUB", "RJ45", "USB", "WP"):
        p = np.asarray(sc[TASKS[name].fixture_scene]["pos"]) * 1000 + SCENE_TO_WORLD * 1000
        tasks[name] = p[:2]
    markers = [(mk["id"], world(np.asarray(mk["plate_mm"]))) for mk in
               __import__("json").loads((plate_dir / "markers.json").read_text())["markers"]]
    cell = 30.0 / 6
    posts = post_positions(outline, holes)
    mounts = place_mounts(6, 18.0, posts, outline, holes, R, t,
                          [(np.asarray(mk["plate_mm"]), 15.0 + cell + 2.0) for mk in
                           __import__("json").loads((plate_dir / "markers.json").read_text())["markers"]])
    return dict(
        outline=world(outline), holes=[(world(h["c"]), h["size"]) for h in holes], tasks=tasks, markers=markers,
        mounts=[world(c) for c in mounts], foot=foot, ped_c=ped_c, ped_h=ped_h, joints=joints, feet=feet, deck=deck,
        plate_top=plate_top, base_z=ROBOT.base_height * 1000 + lift, x_edge=x_edge,
        y_sides=(world(np.array([0.0, 158.0]))[1], world(np.array([outline[:, 0].max(), 158.0]))[1]),
        size=(np.ptp(outline[:, 0]), np.ptp(outline[:, 1])), plate_mesh=plate_dir / "task_plate.stl",
        inlay_mesh=plate_dir / "task_plate_inlay.stl", plate_R=R, plate_t=t, ymax=outline[:, 1].max(), m=m, lift=lift)


def top_view(G):
    s = Sheet(0.5, (40.0, 105.0))
    s.title("Piper and NIST plate: top view (1:2)",
            "the Piper's base axis at the origin; x towards the plate, y to the left; all distances in mm")
    s.poly(G["outline"], INK, (235, 236, 238), 0.4)
    for c, size in G["holes"]:
        s.circle(c, max(size) / 2, GREY, None, 0.2)
    for c in G["mounts"]:
        s.circle(c, 5.25, RED, None, 0.3)
        s.line(c - [4, 0], c + [4, 0], RED, 0.2); s.line(c - [0, 4], c + [0, 4], RED, 0.2)
    for k, c in G["markers"]:
        sq = [c + [-20, -20], c + [20, -20], c + [20, 20], c + [-20, 20]]
        s.poly(sq, INK, (255, 255, 255), 0.25)
        s.poly([c + [-15, -15], c + [15, -15], c + [15, 15], c + [-15, 15]], None, (40, 40, 44))
        s.text(c, f"ArUco {k}", 2.0, (255, 255, 255))
    for name, c in G["tasks"].items():
        if name not in ("Gs", "Gm", "Gl"):
            s.text(c + [0, -7.5], name, 2.2, INK)
    s.text(G["tasks"]["Gm"] + [0, -7.5], "gears", 2.2, INK)
    # the pedestal (dashed) and the Piper's base
    pc, ph = G["ped_c"], G["ped_h"]
    s.poly([pc + [-ph[0], -ph[1]], pc + [ph[0], -ph[1]], pc + [ph[0], ph[1]], pc + [-ph[0], ph[1]]], GREY, None, 0.25)
    s.poly(G["foot"], INK, (215, 218, 224), 0.35)
    s.line((-10, 0), (10, 0), RED, 0.3); s.line((0, -10), (0, 10), RED, 0.3)
    s.text((-30, 0), "Piper base", 2.6, INK, "rm")
    # dimensions
    xe, (yr, yl) = G["x_edge"], G["y_sides"]
    front, far = G["foot"][:, 0].max(), xe + G["size"][1]
    s.line((-70, 0), (far + 45, 0), RED, 0.18, dash=(3.0, 1.5))         # the base's axis, across the plate
    s.dim((front, 0), (xe, 0), 52, f"{xe - front:.1f}")
    s.dim((0, 0), (xe, 0), -62, f"{xe:.1f} axis to plate")
    s.dim((G["foot"][:, 0].min(), 0), (front, 0), -50, f"{front - G['foot'][:, 0].min():.0f}")
    s.dim((far, 0), (far, yr), -12, f"{abs(yr):.1f}")
    s.dim((far, 0), (far, yl), 12, f"{abs(yl):.1f}")
    s.dim((far, yr), (far, yl), -34, f"{G['size'][0]:.0f}")
    s.dim((xe, yr), (far, yr), -14, f"{G['size'][1]:.0f}")
    notes = [f"Base axis on the plate's centreline (red, dashed): {abs(yr):.1f} from the side with the M16 bolt "
             f"(the robot's right, below here),",
             f"{abs(yl):.1f} from the other; {xe:.1f} from the near edge (the R4 / R8 / N12 / P16 / RJ45 row).",
             f"The base's front edge is {xe - front:.1f} from the plate. Red: 6 mounting holes (M5), the base axis.",
             f"Pedestal (dashed): the simulation's, {2 * ph[0]:.0f} x {2 * ph[1]:.0f}; any support works whose top is "
             f"{G['base_z']:.0f} above the table."]
    for k, n in enumerate(notes):
        s.text((12, 20 - k * 4.2), n, 2.6, INK, "ls", paper=True)
    return s.img


def side_view(G):
    s = Sheet(1 / 4, (70.0, 40.0))
    s.title("Piper and NIST plate: side view (1:4)", "the Piper at its home posture, seen from its right; mm")
    xe, depth = G["x_edge"], G["size"][1]
    s.line((-120, 0), (xe + depth + 40, 0), INK, 0.5)
    s.text((-120, -6), "table", 2.6, GREY, "lm")
    feet, top = G["feet"], G["plate_top"]
    s.poly([(xe, feet), (xe + depth, feet), (xe + depth, top), (xe, top)], INK, (60, 62, 66), 0.3)      # deck
    for x0 in (xe, xe + depth - 5):
        s.poly([(x0, 0), (x0 + 5, 0), (x0 + 5, feet), (x0, feet)], INK, (90, 92, 96), 0.2)              # rim
    pc, ph, bz = G["ped_c"], G["ped_h"], G["base_z"]
    s.poly([(pc[0] - ph[0], 0), (pc[0] + ph[0], 0), (pc[0] + ph[0], bz), (pc[0] - ph[0], bz)], INK, (210, 212, 216), 0.3)
    s.text((pc[0], bz / 2), "pedestal", 2.6, INK)
    j = G["joints"]
    for a, b in zip(j[:-1], j[1:]):
        s.line(a[[0, 2]], b[[0, 2]], (90, 96, 110), 1.4)
    for p in j:
        s.circle(p[[0, 2]], 2.5, INK, (255, 255, 255), 0.25)
    s.text(j[-1][[0, 2]] + [8, 0], "TCP (home)", 2.4, INK, "lm")
    s.line((0, bz - 8), (0, bz + 30), RED, 0.25, dash=(2.0, 1.2))
    s.text((0, bz + 34), "base axis", 2.4, RED)
    s.dim((pc[0] - ph[0] - 2, 0), (pc[0] - ph[0] - 2, bz), 30, f"{bz:.0f}")
    s.dim((xe + depth, 0), (xe + depth, top), -24, f"{top:.0f}")
    s.dim((xe + depth, 0), (xe + depth, feet), -54, f"{feet:.0f} feet")
    s.dim((xe, top), (xe, bz), 30, f"{bz - top:.0f}")
    s.dim((0, -8), (xe, -8), -18, f"{xe:.1f}")
    s.dim((xe, -8), (xe + depth, -8), -18, f"{depth:.0f}")
    notes = [f"Pedestal top (the Piper's mounting face) {bz:.0f} above the table: {bz - top:.0f} above the plate's top,",
             f"as in the simulation. Plate: {G['deck']:.0f} deck on {feet:.0f} feet, top {top:.0f} above the table."]
    for k, n in enumerate(notes):
        s.text((12, 16 - k * 4.2), n, 2.6, INK, "ls", paper=True)
    return s.img


def view_3d(G, size=(3300, 2000)):
    """A MuJoCo render: the Piper at home on its pedestal, the printed plate on its feet, with labels."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(build_xml("R16", visual=True))
    wb = root.find("worldbody")
    for e in list(wb):
        if e.tag in ("geom", "body") and e.get("name") not in ("link0",) or e.get("name") in ("part", "fixture"):
            if e.tag != "light":
                wb.remove(e)
    lift = G["lift"] / 1000
    link0 = wb.find("body[@name='link0']")
    link0.set("pos", f"0 0 {ROBOT.base_height + lift}")
    asset = root.find("asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="flat", rgb1="1 1 1", rgb2="1 1 1", width="32", height="32")
    # the plate (as printed, turned top up) and its markers' white, in the robot's frame (m)
    def placed(stl):
        mesh = trimesh.load(stl)
        v = mesh.vertices.copy()
        v[:, 1] = G["ymax"] - v[:, 1]; v[:, 2] = G["deck"] - v[:, 2]        # undo the print's flip
        w = (v[:, :2] - G["plate_t"]) @ G["plate_R"]
        xy = np.c_[-w[:, 1], w[:, 0]] / 1000 + SCENE_TO_WORLD[:2]
        return np.c_[xy, (v[:, 2] + G["feet"]) / 1000], mesh.faces[:, ::-1] if True else mesh.faces
    for name, stl, rgba in (("plate", G["plate_mesh"], "0.07 0.07 0.08 1"), ("white", G["inlay_mesh"], "0.97 0.97 0.97 1")):
        v, f = placed(stl)
        ET.SubElement(asset, "mesh", name=f"draw_{name}", vertex=" ".join(f"{x:.6f}" for x in v.ravel()),
                      face=" ".join(str(int(i)) for i in f.ravel()))
        ET.SubElement(wb, "geom", type="mesh", mesh=f"draw_{name}", rgba=rgba, contype="0", conaffinity="0")
    ped_c, ped_h = G["ped_c"] / 1000, G["ped_h"] / 1000
    bz = G["base_z"] / 1000
    ET.SubElement(wb, "geom", type="box", pos=f"{ped_c[0]} {ped_c[1]} {bz / 2}", size=f"{ped_h[0]} {ped_h[1]} {bz / 2}",
                  rgba="0.72 0.73 0.76 1", contype="0", conaffinity="0")
    ET.SubElement(wb, "geom", type="box", pos="0.15 0 -0.01", size="0.45 0.4 0.01", rgba="0.86 0.80 0.70 1",
                  contype="0", conaffinity="0")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.vis.global_.offwidth, m.vis.global_.offheight = size
    d = mujoco.MjData(m)
    ix = Indices(m)
    d.qpos[ix.arm_qpos] = HOME_Q
    d.qpos[ix.finger_qpos] = ROBOT.finger_open
    mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.16, 0.0, 0.16]
    cam.distance, cam.azimuth, cam.elevation = 1.25, 215.0, -22.0
    r.update_scene(d, cam)
    img = Image.fromarray(r.render())
    fovy = math.radians(m.vis.global_.fovy)
    az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    up = np.array([-math.sin(el) * math.cos(az), -math.sin(el) * math.sin(az), math.cos(el)])
    right = np.cross(fwd, up)
    pos = np.asarray(cam.lookat) - cam.distance * fwd
    f_px = (size[1] / 2) / math.tan(fovy / 2)

    def proj(p):
        q = np.asarray(p, float) - pos
        zc = q @ fwd
        return (size[0] / 2 + f_px * (q @ right) / zc, size[1] / 2 - f_px * (q @ up) / zc)

    draw = ImageDraw.Draw(img)
    fnt = font(3.6)
    xe, top = G["x_edge"] / 1000, G["plate_top"] / 1000

    def label(p, text, dx, dy):
        a = proj(p)
        b = (a[0] + dx, a[1] + dy)
        draw.line([a, b], fill=ACCENT, width=5)
        draw.ellipse([a[0] - 9, a[1] - 9, a[0] + 9, a[1] + 9], fill=ACCENT)
        draw.text((b[0], b[1]), text, font=fnt, fill=INK, anchor="mm",
                  stroke_width=6, stroke_fill=(255, 255, 255))

    label([ped_c[0] + ped_h[0], -ped_h[1], bz], f"pedestal top: {G['base_z']:.0f} mm above the table", 700, -120)
    label([xe, 0.0, top], f"plate top {G['plate_top']:.0f} mm; its edge {G['x_edge']:.1f} mm from the base axis",
          -700, -260)
    label([xe + 0.1, -0.158, G["feet"] / 2000], f"{G['feet']:.0f} mm feet", 350, 220)
    return img


def template(G):
    """1:1: the plate's near edge and the Piper's base footprint at its place, to print at actual size."""
    s = Sheet(1.0, (A4[0] / 2, 25.0))
    xe = G["x_edge"]
    # the robot's frame turned so that the plate's edge runs across the page: model (x, y) -> paper (-y, xe - x)
    T = lambda p: np.array([-p[1], xe - p[0]])
    s.title("Piper base placement template (1:1)", "print at 100% / actual size; the bar at the top right must measure 100 mm")
    yr, yl = G["y_sides"]
    s.line(T((xe, yr)), T((xe, yl)), INK, 0.8)
    s.text(T((xe, 0)) + [0, -6], "the plate's near edge (the R4 / R8 / N12 / P16 / RJ45 row): put this line on it",
           3.0, INK)
    for y, label in ((yr, "M16 side"), (yl, "other side")):
        if abs(T((xe, y))[0]) < A4[0] / 2 - 5:
            s.line(T((xe, y)), T((xe, y)) + [0, 8], INK, 0.5)
            s.text(T((xe, y)) + [0, 11], label, 2.6, INK)
    s.text(T((xe, 0)) + [0, -11], f"the base axis is {abs(yr):.1f} mm from the plate's M16 side, {abs(yl):.1f} mm from "
                                    f"the other (the plate's centreline, 1.2 mm off)", 2.6, GREY)
    pc, ph = G["ped_c"], G["ped_h"]
    s.poly([T(pc + [-ph[0], -ph[1]]), T(pc + [ph[0], -ph[1]]), T(pc + [ph[0], ph[1]]), T(pc + [-ph[0], ph[1]])],
           GREY, None, 0.3)
    s.poly([T(p) for p in G["foot"]], INK, (225, 228, 233), 0.5)
    s.line(T((-15, 0)), T((15, 0)), RED, 0.4); s.line(T((0, -15)), T((0, 15)), RED, 0.4)
    s.text(T((0, 0)) + [0, -20], "Piper base (its outline at the bottom), the base axis red", 2.8, INK)
    front = G["foot"][:, 0].max()
    s.dim(T((0, 0)), T((xe, 0)), 60, f"{xe:.1f} mm")
    s.dim(T((front, 0)), T((xe, 0)), -45, f"{xe - front:.1f} mm")
    s.line((180, 185), (280, 185), INK, 0.5, paper=True)
    for x in (180, 280):
        s.line((x, 183), (x, 187), INK, 0.5, paper=True)
    s.text((230, 189), "100 mm", 2.8, INK, paper=True)
    return s.img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plate", type=Path, default=ROOT / "print/task_plate", help="build_task_plate.py's output")
    ap.add_argument("--plate-stl", type=Path,
                    default=Path.home() / "Downloads/gmc_laser_plate/GMC_Laser_Plate_H2D_trimmed_5mm.stl",
                    help="the given plate's STL (its outline and holes)")
    ap.add_argument("--out", type=Path, default=ROOT / "print/setup")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    G = geometry(a.plate, a.plate_stl)
    pages = [top_view(G), side_view(G)]
    shot = view_3d(G)
    page3 = Sheet()
    page3.title("Piper and NIST plate: 3D view", "the Piper at its home posture on its pedestal, the plate on its feet")
    w, h = page3.w - 2 * page3.w_px(10), page3.h - page3.w_px(40)
    shot.thumbnail((w, h))
    page3.img.paste(shot, (page3.w_px(10), page3.w_px(26)))
    pages.append(page3.img)
    pages[0].save(a.out / "piper_setup.pdf", save_all=True, append_images=pages[1:], resolution=DPI)
    template(G).save(a.out / "piper_base_template_1to1.pdf", resolution=DPI)
    for k, img in enumerate(pages + [template(G)]):
        img.resize((img.width // 3, img.height // 3)).save(a.out / f"page{k + 1}.png")
    print(f"axis to the plate's edge {G['x_edge']:.1f} mm, base front to it {G['x_edge'] - G['foot'][:, 0].max():.1f} mm, "
          f"pedestal top {G['base_z']:.0f} mm, plate top {G['plate_top']:.0f} mm")
    print("wrote", a.out / "piper_setup.pdf", "and", a.out / "piper_base_template_1to1.pdf")


if __name__ == "__main__":
    main()
