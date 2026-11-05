"""The robot of the scenes, chosen per process by $ASSEMBLENIST_ROBOT: "panda" (the Franka Panda, default) or
"piper" (the AgileX Piper). train.py, evaluate.py and the tools set it from --robot before the simulation modules
load; a checkpoint records its robot, and evaluating it with another is an error.

Both MJCF models follow the Menagerie Panda's naming: the base body link0, the arm's revolute joints joint1..joint<n>
(about each body's z, at its origin), the jointless hand, the fingers left_finger/right_finger (the right one the
left one turned 180 degrees about the hand's z) on slide joints finger_joint1/2 along their y, opening from 0, coupled
by a joint equality and driven together through the tendon "split" by the last actuator; scene.py adds the tcp site.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RobotSpec:
    name: str
    xml: Path                       # its MJCF (the scene's root document)
    meshdir: Path
    n_arm: int                      # arm joints
    home_q: tuple                   # the home posture (TCP pointing down)
    finger_open: float              # each finger's travel [m]
    kp: tuple                       # joint impedance (PD position servos) and limits
    kd: tuple
    torque_limit: tuple
    velocity_limit: tuple
    force_limit: float              # the TCP force (from the joint torques) that ends an episode as unsafe [N]; 0: none
    tcp_offset: float               # along the hand's z, to the middle of the fingertip pads
    pad_offset: float               # a finger's pad face, inboard of its joint's opening
    action_scale_joints: tuple      # joint increments per unit action
    base_height: float              # the base above the table (a pedestal)
    board_center_x: float           # the board's centre in front of the base
    gripper_force: float            # both fingers [N]
    gripper_kp: float               # on the split tendon (twice per finger)
    gripper_kv: float
    finger_damping: float
    yaw_symmetric: bool             # a grasp turned 180 degrees about the TCP's z is the same grasp (IK may use it)
    bank_fine_families: str         # task families whose reset banks are built with the stiff-contact CPU physics

    @property
    def n_q(self):                  # qpos: arm, fingers, part (7)
        return self.n_arm + 2 + 7

    @property
    def n_v(self):
        return self.n_arm + 2 + 6

    @property
    def proprio_dim(self):          # tcp pose 7, twist 6, arm joints, fingers 2, previous action (arm + gripper)
        return 13 + self.n_arm + 2 + self.n_arm + 1

    @property
    def act_dim(self):
        return self.n_arm + 1


PANDA = RobotSpec(
    name="panda", xml=ROOT / "assets/franka/panda.xml", meshdir=ROOT / "assets/franka/assets", n_arm=7,
    home_q=(0.0, -0.3, 0.0, -2.2, 0.0, 2.0, 0.785), finger_open=0.04,
    # libfranka joint impedance example gains (paper: "manufacturer's libfranka stiffness and damping")
    kp=(600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0), kd=(50.0, 50.0, 50.0, 50.0, 30.0, 25.0, 15.0),
    torque_limit=(87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0),
    velocity_limit=(2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61), force_limit=0.0,
    tcp_offset=0.1034, pad_offset=0.0015, action_scale_joints=(0.05, 0.05, 0.05, 0.06, 0.07, 0.1, 0.17),
    base_height=0.0, board_center_x=0.50,
    # Factory-style gripper: 7500 N/m, 173 N s/m per finger, 35 N per finger (Franka Hand: 70 N continuous)
    gripper_force=70.0, gripper_kp=15000.0, gripper_kv=346.0, finger_damping=300.0, yaw_symmetric=False,
    bank_fine_families="gear+nut")

PIPER = RobotSpec(
    name="piper", xml=ROOT / "assets/piper/piper.xml", meshdir=ROOT / "assets/piper", n_arm=6,
    # the TCP 0.2 m out and 4 cm above the base (pointing down, its yaw 180 degrees: joint6 turns +-120 degrees)
    home_q=(0.0, 1.434, -0.609, 0.0, 0.834, 0.0), finger_open=0.035,
    # for its ~1 kg links: about the Panda's natural frequencies, overdamped; its motors' continuous torques
    kp=(200.0, 200.0, 200.0, 60.0, 60.0, 30.0), kd=(15.0, 15.0, 15.0, 5.0, 5.0, 3.0),
    # the real arm pushes down ~6 kg near its base, ~3 kg at the workspace's centre and ~1.5 kg far out (59, 29, 15 N,
    # measured with a scale): torque-limited as its motors (gravity is compensated here), these push 58 N near the
    # base, 29 N at the board's centre and 17 N at its far corners (30, 30, 30, 10, 10, 10 N m pushed 72-314 N, and a
    # policy forced nuts down their bolts with 330-390 N); its URDF's joint speeds (5 rad/s, the last joint 3); and
    # pushing harder than 50 N (at its TCP, from the joint torques) is unsafe
    torque_limit=(8.0, 7.0, 5.6, 4.0, 4.0, 4.0), velocity_limit=(5.0, 5.0, 5.0, 5.0, 5.0, 3.0), force_limit=50.0,
    # joint 6 (its URDF's 3 rad/s, the others 5) at 0.06 rad per unit action, 1.5 rad/s at 1: at 0.1 (2.5 rad/s) the
    # light wrist crossed 3 rad/s under exploration noise, and 15% of training episodes ended on that joint's limit
    tcp_offset=0.1358 - 0.011, pad_offset=0.0, action_scale_joints=(0.05, 0.05, 0.05, 0.07, 0.07, 0.06),
    # on an 8 cm pedestal, the board's centre 0.245 m out: pointing down (its wrist pitch turns +-70 degrees, so only
    # from ~25 cm below its base to 5 cm above), it reaches all 20 tasks' goals (2 to 8 cm above them) and 92% of the
    # board 3 cm above it, also with the board 5 mm nearer or farther or the pedestal 1 cm higher (higher pedestals
    # lose R4, R8 and N12 near the base; a farther board N8 and N16)
    base_height=0.08, board_center_x=0.245,
    gripper_force=50.0, gripper_kp=15000.0, gripper_kv=346.0, finger_damping=300.0, yaw_symmetric=True,
    # at 2.5 ms its fingers on a 4 mm peg swing ~1.4 mm and the part slips out (near-mating states settled 1 in 2000);
    # at 0.5 ms with stiff contacts they hold it within 0.1 mm
    bank_fine_families="rod+peg+gear+nut+connector")

ROBOTS = {r.name: r for r in (PANDA, PIPER)}


def robot_name():
    name = os.environ.get("ASSEMBLENIST_ROBOT", "panda")
    if name not in ROBOTS:
        raise ValueError(f"ASSEMBLENIST_ROBOT={name!r}: one of {sorted(ROBOTS)}")
    return name


ROBOT = ROBOTS[robot_name()]


def select_from_argv(argv):
    """Set $ASSEMBLENIST_ROBOT from a --robot option in argv (before the simulation modules load)."""
    for i, a in enumerate(argv):
        if a == "--robot" and i + 1 < len(argv):
            os.environ["ASSEMBLENIST_ROBOT"] = argv[i + 1]
        elif a.startswith("--robot="):
            os.environ["ASSEMBLENIST_ROBOT"] = a.split("=", 1)[1]
