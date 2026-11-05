"""The AgileX Piper as an MJCF model with the Menagerie Panda's naming (robot_spec.py): assets/piper/piper.xml.

python tools/build_piper_mjcf.py

From assets/piper/piper.urdf (built by Metamorphysics' build_piper_obj_assets.py from piper_ros: its kinematics and
inertias, textured OBJ visuals, convex-hull collisions, the jaws' boxes):
  link0          the base (base_link), link1..link6 on joint1..joint6
  hand           the gripper (gripper_base, welded to link6)
  left_finger    the jaw that opens toward the hand's +y (link8), right_finger the other (link7), each in a frame
                 aligned with the hand (the right one turned 180 degrees about z), on finger_joint1/2 along y, 0..0.035
The jaws' URDF frames are each other's turn by 180 degrees about the hand's z, as the Panda's fingers are, so their
geometry goes into these frames unchanged. Drives, gains and limits are scene.py's (from robot_spec.PIPER).
"""
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assembly_policy.sim.robot import mat_to_quat, quat_mul, quat_to_mat   # noqa: E402

DIR = ROOT / "assets/piper"
ARM = [f"link{i}" for i in range(1, 7)]
JAW_TRAVEL = 0.035


def numbers(text, default=(0.0, 0.0, 0.0)):
    return np.array([float(x) for x in text.split()]) if text else np.array(default, float)


def rpy_quat(rpy):
    """URDF roll-pitch-yaw (fixed axes x, y, z) as a quaternion (w, x, y, z)."""
    r, p, y = rpy
    qx = np.array([math.cos(r / 2), math.sin(r / 2), 0, 0])
    qy = np.array([math.cos(p / 2), 0, math.sin(p / 2), 0])
    qz = np.array([math.cos(y / 2), 0, 0, math.sin(y / 2)])
    return quat_mul(qz, quat_mul(qy, qx))


def fmt(v):
    return " ".join(f"{x:.9g}" for x in np.ravel(v))


def main():
    urdf = ET.parse(DIR / "piper.urdf").getroot()
    links = {l.get("name"): l for l in urdf.findall("link")}
    joints = {j.find("child").get("link"): j for j in urdf.findall("joint")}

    def origin(element):
        o = element.find("origin") if element is not None else None
        return (numbers(o.get("xyz")) if o is not None else np.zeros(3),
                rpy_quat(numbers(o.get("rpy"))) if o is not None else np.array([1.0, 0, 0, 0]))

    root = ET.Element("mujoco", model="piper")
    ET.SubElement(root, "compiler", angle="radian", meshdir=".", texturedir=".", autolimits="true")
    ET.SubElement(root, "option", integrator="implicitfast")
    default = ET.SubElement(ET.SubElement(root, "default"), "default", {"class": "piper"})
    ET.SubElement(default, "material", specular="0.3", shininess="0.3")
    ET.SubElement(default, "joint", armature="0.05", damping="1", axis="0 0 1")
    ET.SubElement(default, "general", dyntype="none", biastype="affine")
    finger = ET.SubElement(default, "default", {"class": "finger"})
    ET.SubElement(finger, "joint", axis="0 1 0", type="slide", range=f"0 {JAW_TRAVEL}", armature="0.01")
    ET.SubElement(ET.SubElement(default, "default", {"class": "visual"}), "geom", type="mesh", contype="0",
                  conaffinity="0", group="2")
    ET.SubElement(ET.SubElement(default, "default", {"class": "collision"}), "geom", type="mesh", group="3")
    asset = ET.SubElement(root, "asset")
    for name in ["base_link", *ARM, "gripper_base", "link7", "link8"]:
        ET.SubElement(asset, "texture", name=name, type="2d", file=f"{name}.png")
        ET.SubElement(asset, "material", name=name, texture=name, **{"class": "piper"})
        ET.SubElement(asset, "mesh", name=name, file=f"{name}.obj")
        if (DIR / "collision" / f"{name}.obj").exists():
            ET.SubElement(asset, "mesh", name=f"{name}_c", file=f"collision/{name}.obj")
    world = ET.SubElement(root, "worldbody")

    def inertial(body, link):
        i = links[link].find("inertial")
        pos, quat = origin(i)
        t = i.find("inertia")
        a = {k: float(t.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")}
        R = quat_to_mat(quat)
        I = R @ np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]],
                          [a["ixz"], a["iyz"], a["izz"]]]) @ R.T
        ET.SubElement(body, "inertial", pos=fmt(pos), mass=f"{float(i.find('mass').get('value')):.9g}",
                      fullinertia=fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))

    def geoms(body, link, pos=np.zeros(3), quat=np.array([1.0, 0, 0, 0]), boxes=False):
        """The link's visual and collision geoms in body, the link's frame at (pos, quat) in it."""
        ET.SubElement(body, "geom", mesh=link, material=link, pos=fmt(pos), quat=fmt(quat), **{"class": "visual"})
        if boxes:
            for c in links[link].findall("collision"):
                box = c.find("geometry/box")
                cpos, cquat = origin(c)
                ET.SubElement(body, "geom", type="box", size=fmt(numbers(box.get("size")) / 2),
                              pos=fmt(pos + quat_to_mat(quat) @ cpos), quat=fmt(quat_mul(quat, cquat)),
                              **{"class": "collision"})
        elif (DIR / "collision" / f"{link}.obj").exists():
            ET.SubElement(body, "geom", mesh=f"{link}_c", pos=fmt(pos), quat=fmt(quat), **{"class": "collision"})

    base = ET.SubElement(world, "body", name="link0", childclass="piper")
    inertial(base, "base_link")
    geoms(base, "base_link")
    parent = base
    for k, link in enumerate(ARM):
        j = joints[link]
        pos, quat = origin(j)
        body = ET.SubElement(parent, "body", name=link, pos=fmt(pos), quat=fmt(quat))
        inertial(body, link)
        lim = j.find("limit")
        ET.SubElement(body, "joint", name=f"joint{k + 1}", range=f"{lim.get('lower')} {lim.get('upper')}")
        geoms(body, link)
        parent = body
    hand = ET.SubElement(parent, "body", name="hand")          # (joint6_to_gripper_base: welded, identity)
    inertial(hand, "gripper_base")
    geoms(hand, "gripper_base")
    turn = np.array([0.0, 0, 0, 1])                            # 180 degrees about z
    for name, jaw, frame in (("left_finger", "link8", np.array([1.0, 0, 0, 0])), ("right_finger", "link7", turn)):
        pos, quat = origin(joints[jaw])
        # the jaw's URDF frame in the finger's frame (at the joint origin, aligned with the hand or turned)
        local = quat_mul(np.array([frame[0], *-frame[1:]]), quat)
        body = ET.SubElement(hand, "body", name=name, pos=fmt(pos), quat=fmt(frame))
        inertial_q = local
        i = links[jaw].find("inertial")
        ipos, _ = origin(i)
        ET.SubElement(body, "inertial", pos=fmt(quat_to_mat(local) @ ipos),
                      mass=f"{float(i.find('mass').get('value')):.9g}", diaginertia="1e-5 1e-5 1e-5")
        ET.SubElement(body, "joint", name=f"finger_joint{1 if name == 'left_finger' else 2}", **{"class": "finger"})
        geoms(body, jaw, np.zeros(3), local, boxes=True)
    tendon = ET.SubElement(ET.SubElement(root, "tendon"), "fixed", name="split")
    for f in ("finger_joint1", "finger_joint2"):
        ET.SubElement(tendon, "joint", joint=f, coef="0.5")
    ET.SubElement(ET.SubElement(root, "equality"), "joint", joint1="finger_joint1", joint2="finger_joint2",
                  solimp="0.95 0.99 0.001", solref="0.005 1")
    actuators = ET.SubElement(root, "actuator")
    for k in range(len(ARM)):
        lim = joints[ARM[k]].find("limit")
        ET.SubElement(actuators, "general", name=f"actuator{k + 1}", joint=f"joint{k + 1}",
                      ctrlrange=f"{lim.get('lower')} {lim.get('upper')}", gainprm="100", biasprm="0 -100 -10",
                      **{"class": "piper"})
    ET.SubElement(actuators, "general", name=f"actuator{len(ARM) + 1}", tendon="split", ctrlrange=f"0 {JAW_TRAVEL}",
                  gainprm="100", biasprm="0 -100 -10", **{"class": "piper"})
    from assembly_policy.sim.robot_spec import PIPER
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="home",
                  qpos=fmt([*PIPER.home_q, JAW_TRAVEL, JAW_TRAVEL]))
    ET.SubElement(ET.SubElement(root, "contact"), "exclude", body1="link0", body2="link1")
    ET.indent(root)
    (DIR / "piper.xml").write_text(ET.tostring(root, encoding="unicode") + "\n")
    print("wrote", DIR / "piper.xml")


if __name__ == "__main__":
    main()
