"""Where the robot stands relative to the board, chosen per process by $ASSEMBLENIST_LAYOUT: "nominal" (default: the
robot spec's base_height and board_center_x) or a calibrated cell, assets/layouts/<name>.json (or a path to one).

A layout file gives the real arm's base height above its table and the real board's pose in the arm's world
("board_world": nominal board -> arm world, the base at (0, 0, base_height)). The simulation keeps the board, its
fixtures and the kitting trays where they are nominally and moves the arm's base instead, to
BASE = board_world^-1 @ (0, 0, base_height): the same arm-board geometry, while everything the policy observes in the
world frame (the TCP's pose, the parts', the mating points) stays in the board's frame as in training. Only the joint
angles that reach a given TCP pose change (tools/relayout_banks.py moves a bank's start states to a layout).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .robot_spec import ROBOT

ROOT = Path(__file__).resolve().parents[2]
LAYOUT_DIR = ROOT / "assets/layouts"


def layout_name():
    return os.environ.get("ASSEMBLENIST_LAYOUT", "nominal") or "nominal"


def load_layout(name):
    """(base position, base rotation 3x3, the layout's dict) in the simulation's world."""
    if name == "nominal":
        return np.array([0.0, 0.0, ROBOT.base_height]), np.eye(3), {}
    path = Path(name) if name.endswith(".json") else LAYOUT_DIR / f"{name}.json"
    d = json.loads(path.read_text())
    if d.get("robot", ROBOT.name) != ROBOT.name:
        raise ValueError(f"layout {name} is for the {d['robot']}; the simulation's robot is {ROBOT.name}")
    T = np.eye(4)
    T[2, 3] = d["base_height"]
    base = np.linalg.inv(np.asarray(d["board_world"], float)) @ T
    return base[:3, 3].copy(), base[:3, :3].copy(), d


LAYOUT = layout_name()
BASE_POS, BASE_ROT, _ = load_layout(LAYOUT)


def select_from_argv(argv):
    """Set $ASSEMBLENIST_LAYOUT from a --layout option in argv (before the simulation modules load)."""
    for i, a in enumerate(argv):
        if a == "--layout" and i + 1 < len(argv):
            os.environ["ASSEMBLENIST_LAYOUT"] = argv[i + 1]
        elif a.startswith("--layout="):
            os.environ["ASSEMBLENIST_LAYOUT"] = a.split("=", 1)[1]
