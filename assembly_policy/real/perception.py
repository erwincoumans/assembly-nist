"""Part poses for the policy on a real arm, from a camera tracker riding on the gripper (ArUco tags, a pose tracker):
what the simulation's perception profiles give the policy in training (rl/obs_noise.py), from real sightings.

A tracker reports poses in the arm's world (its base at (0, 0, base_height), unrotated: the layout's frame, layout.py);
the policy observes the simulation's world (the nominal board's frame): arm_to_sim() maps them. A printed part's frame
may differ from the simulation's mesh frame by a shift (PART_FRAME_SHIFT: the printed parts' manifests'
source_shift_mm).

PartBelief keeps one part's pose between sightings, as profile real_lock: a sighting replaces the belief; unseen and
not held, the part stays where it was last seen; held (the fingers stopped on it near the belief, as ObsNoise detects a
grasp), it moves with the gripper at the offset locked when the fingers closed. Sightings of a held part (the wrist
camera may still see it) re-lock that offset, unless held_sightings is off. In training (profile real) a hidden part's
pose is the simulation's with ~1 mm noise; the lock is the fallback that real perception can give (the policy relies on
seeing a held part move in contact: with the lock alone it succeeded rarely in the simulation), so an in-hand
estimator (inhand.py) corrects the belief's pose for the policy; the belief itself stays uncorrected, as in its fit.
"""
from __future__ import annotations

import numpy as np

from ..rl.obs_noise import GRIP_MIN, GRIP_REACH, GRIP_RELEASE, GRIP_STILL, OCCLUDE
from ..sim.layout import LAYOUT, load_layout
from ..sim.robot import FINGER_OPEN, mat_to_quat, quat_to_mat

# printed part frame -> simulation mesh frame: the print's vertices are the mesh's minus this shift [m]
PART_FRAME_SHIFT = {"gear_large": (-0.03025, 0.0, 0.005)}


def arm_to_sim(layout=LAYOUT):
    """4x4: the arm's world -> the simulation's (the inverse of the layout's board_world)."""
    _, _, d = load_layout(layout)
    return np.linalg.inv(np.asarray(d.get("board_world", np.eye(4)), float))


def printed_to_mesh(T, stem):
    """A printed part's pose (4x4, its print frame) -> the simulation mesh frame's pose."""
    s = np.eye(4)
    s[:3, 3] = -np.asarray(PART_FRAME_SHIFT.get(stem, (0.0, 0.0, 0.0)))
    return np.asarray(T, float) @ s


class PartBelief:
    def __init__(self, held_sightings=True, occlude=OCCLUDE):
        self.held_sightings, self.occlude = held_sightings, occlude
        self.p = self.R = None
        self.held, self.finger, self.grasp_f = False, None, 0.0
        self.grasp_p, self.grasp_R = np.zeros(3), np.eye(3)
        self.age = 0                                    # control steps since the last sighting

    def reset(self, p, R):
        """A new episode, the part sighted at (p, R) (the simulation's world)."""
        self.p, self.R = np.asarray(p, float).copy(), np.asarray(R, float).copy()
        self.held, self.finger, self.age = False, None, 0

    def update(self, tcp_p, tcp_R, finger, sighting=None):
        """One control step. tcp_p, tcp_R: the TCP's pose; finger (2,): the fingers' openings [m]; sighting: (p, R) of
        the part this step (the simulation's world) or None. Returns (p, quat wxyz, held, sighted)."""
        if self.p is None:
            if sighting is None:
                raise RuntimeError("no sighting of the part yet")
            self.reset(*sighting)
        f = float(np.mean(finger))
        sighted = sighting is not None and (self.held_sightings or not self.held)
        if sighted:
            self.p, self.R = np.asarray(sighting[0], float).copy(), np.asarray(sighting[1], float).copy()
            self.age = 0
        else:
            self.age += 1
        still = self.finger is None or abs(f - self.finger) < GRIP_STILL
        near = np.linalg.norm(self.p - tcp_p) < GRIP_REACH
        grasp = not self.held and GRIP_MIN < f < FINGER_OPEN - 0.003 and still and near
        if grasp:
            self.grasp_f = f
        held = grasp or (self.held and GRIP_MIN < f < self.grasp_f + GRIP_RELEASE)
        if grasp or (held and sighted):                 # (re)lock the grasp at the believed pose
            self.grasp_p, self.grasp_R = tcp_R.T @ (self.p - tcp_p), tcp_R.T @ self.R
        if held and not sighted:
            self.p, self.R = tcp_p + tcp_R @ self.grasp_p, tcp_R @ self.grasp_R
        self.held, self.finger = held, f
        return self.p.copy(), mat_to_quat(self.R[None])[0], held, sighted

    def visible(self, part_p, tcp_p):
        """The simulation's camera model: a part not held and beyond `occlude` of the TCP is seen."""
        return not self.held and np.linalg.norm(np.asarray(part_p) - tcp_p) > self.occlude


def quat_mat(q):
    return quat_to_mat(np.asarray(q, float))
