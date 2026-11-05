"""Move a bank of start states to another layout (sim/layout.py): the robot's base moves, the board, the trays and the
parts stay. Every state keeps its hand pose in the world (so a grasp, a part held near its fixture or the gripper over
a tray are unchanged): its arm joints are solved again by inverse kinematics from the old ones, the arm's joint
velocities mapped to keep the hand's twist. States whose solution misses the pose (> 0.05 mm, 0.5 mrad) or leaves the
joint limits are dropped (counted in the bank's json).

ASSEMBLENIST_ROBOT=piper python tools/relayout_banks.py --src data/banks_piper_tray --dst data/banks_piper_tray_real \
    --layout piper_real
"""
from __future__ import annotations

import os
import sys

if "--layout" in sys.argv[:-1]:
    os.environ["ASSEMBLENIST_LAYOUT"] = sys.argv[sys.argv.index("--layout") + 1]

import argparse
import copy
import json
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assembly_policy.sim.kinematics import FrankaFK                     # noqa: E402
from assembly_policy.sim.layout import LAYOUT, load_layout              # noqa: E402
from assembly_policy.sim.robot import ARM_DOF                           # noqa: E402
from assembly_policy.sim.scene import build_xml                         # noqa: E402

POS_TOL, ROT_TOL = 5e-5, 5e-4


def jacobian(f):
    """(N, 6, n): the hand's linear and angular velocity per joint speed."""
    A, O, p = f["axes"], f["origins"], f["hand_p"]
    return np.concatenate([np.cross(A, p[:, None] - O), A], 2).transpose(0, 2, 1)


def pose_error(f, p, R):
    """(N, 6): position and rotation (axis-angle, world frame) from f's hand pose to (p, R)."""
    dR = R @ f["hand_R"].transpose(0, 2, 1)
    w = 0.5 * np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1)
    return np.concatenate([p - f["hand_p"], w], 1)


def solve(fk, q0, p, R, lo, hi, iters=50):
    q = q0.copy()
    for _ in range(iters):
        f = fk.forward(q)
        e = pose_error(f, p, R)
        J = jacobian(f)
        JJ = J @ J.transpose(0, 2, 1) + 1e-8 * np.eye(6)
        q = q + (J.transpose(0, 2, 1) @ np.linalg.solve(JJ, e[:, :, None]))[:, :, 0]
    f = fk.forward(q)
    e = pose_error(f, p, R)
    ok = (np.linalg.norm(e[:, :3], axis=1) < POS_TOL) & (np.linalg.norm(e[:, 3:], axis=1) < ROT_TOL) \
        & np.all((q >= lo) & (q <= hi), 1)
    return q, ok, f


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--layout", default=LAYOUT, help="the destination's layout (sim/layout.py)")
    ap.add_argument("--src-layout", default="nominal", help="the source bank's layout")
    a = ap.parse_args()
    if a.layout != LAYOUT:
        raise SystemExit("pass --layout first on the command line (it is read before the simulation modules load)")
    a.dst.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_string(build_xml("R16"))
    fk = FrankaFK(m)                                               # the destination's base (this process's layout)
    src_fk = copy.copy(fk)
    src_fk.base_pos, src_fk.base_rot, _ = load_layout(a.src_layout)
    joints = [m.body_jntadr[b] for b in fk.body[:ARM_DOF]]
    lo, hi = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
    total = {}
    for path in sorted(a.src.glob("*.npz")):
        z = dict(np.load(path))
        s = z["states"]
        nq = (s.shape[1] - 1 + 1) // 2                             # 1 + nq + nv, nv = nq - 1 (one free part)
        q0 = s[:, 1:1 + ARM_DOF].astype(float)
        f0 = src_fk.forward(q0)
        q, ok, f = solve(fk, q0, f0["hand_p"], f0["hand_R"], lo, hi)
        qd0 = s[:, 1 + nq:1 + nq + ARM_DOF].astype(float)
        twist = (jacobian(f0) @ qd0[:, :, None])
        J = jacobian(f)
        qd = (np.linalg.pinv(J) @ twist)[:, :, 0]
        out = s.copy()
        out[:, 1:1 + ARM_DOF], out[:, 1 + nq:1 + nq + ARM_DOF] = q, qd
        keep = {k: v[ok] if len(v) == len(s) else v for k, v in z.items() if k != "states"}
        np.savez_compressed(a.dst / path.name, states=out[ok].astype(s.dtype), **keep)
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        dq = np.abs(q - q0)[ok].max(0) if ok.any() else np.zeros(ARM_DOF)
        meta.update(src=str(a.src), layout=a.layout, src_layout=a.src_layout,
                    relayout=dict(n=int(len(s)), kept=int(ok.sum()), max_joint_change_rad=dq.round(4).tolist()))
        (a.dst / meta_path.name).write_text(json.dumps(meta, indent=1))
        total[path.stem] = (int(ok.sum()), len(s))
        print(f"{path.stem}: kept {ok.sum()}/{len(s)}, joints moved up to {np.degrees(dq).round(1).tolist()} deg", flush=True)
    kept, n = sum(k for k, _ in total.values()), sum(v for _, v in total.values())
    print(f"done: {kept}/{n} states kept ({100 * kept / max(n, 1):.2f}%) in {a.dst} for layout {a.layout}")


if __name__ == "__main__":
    main()
