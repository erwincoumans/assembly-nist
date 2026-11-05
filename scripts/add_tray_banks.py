"""Reset banks with the kitting trays (assembly_policy/sim/kit_tray.py): another bank directory's states, less those
the trays would cut into, plus the "tray" family (a part waiting in its tray's slot) for the kitted tasks.

python scripts/add_tray_banks.py --src data/banks_piper_nut2 --out data/banks_piper_tray --workers 20

The trays are static geoms, so a state of the banks without them is one of the scene with them (the same MuJoCo
state); a state is dropped where a tray's geom and the robot or the part overlap by more than --tol. The tray family
is built as build_banks.py builds the others (the robot's stiff-contact families, seeds namespaced by task, split
and job), --per-family training and --eval-per-family evaluation states per kitted task.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assembly_policy.sim.env import STATE_SPEC  # noqa: E402
from assembly_policy.sim.kit_tray import KITTED  # noqa: E402
from assembly_policy.sim.resets import FAMILIES, ResetGenerator  # noqa: E402
from assembly_policy.sim.robot_spec import ROBOT  # noqa: E402
from assembly_policy.sim.scene import PhysicsConfig  # noqa: E402
from assembly_policy.sim.tasks import resolve_tasks  # noqa: E402
from build_banks import row_hashes, seed_for  # noqa: E402

TRAY = FAMILIES.index("tray")


def pcfg(fine):
    return PhysicsConfig(fine_families=fine, kit_tray=True)


def clear_of_trays(args):
    """Per state of a bank: no tray geom overlapping anything by more than tol."""
    task, states, fine, tol = args
    g = ResetGenerator(task, pcfg(fine), seed=0)
    m, d = g.m, g.d
    tray = np.array([(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, k) or "").startswith("tray_")
                     for k in range(m.ngeom)])
    ok = np.ones(len(states), bool)
    for i, s in enumerate(states):
        mujoco.mj_setState(m, d, s, STATE_SPEC)
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            if (tray[c.geom1] or tray[c.geom2]) and c.dist < -tol:
                ok[i] = False
                break
    return task, ok


def work(args):
    task, split, job, n, fine = args
    g = ResetGenerator(task, pcfg(fine), seed=seed_for("assemblenist_tray_v1", task, split, "tray", job))
    t0 = time.time()
    S, tries = g.generate("tray", n)
    return task, split, job, S, np.asarray(g.levels), tries, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the bank directory without trays")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="all20")
    ap.add_argument("--per-family", type=int, default=640)
    ap.add_argument("--eval-per-family", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=16, help="tray states per job")
    ap.add_argument("--tol", type=float, default=0.0005, help="m of overlap with a tray that drops a state")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--fine-families", default=ROBOT.bank_fine_families)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = resolve_tasks(a.tasks)
    per = {"train": a.per_family, "eval": a.eval_per_family}
    t0 = time.time()
    banks = {(t, s): dict(np.load(src / f"{t}_{s}.npz")) for t in tasks for s in per}
    jobs = [(t, s, j, min(a.chunk, per[s] - i), a.fine_families) for t in tasks if t in KITTED for s in per
            for j, i in enumerate(range(0, per[s], a.chunk))]
    with Pool(a.workers) as pool:
        # (the slow tray jobs first, the checks after them in the same queue)
        tray_res = pool.imap_unordered(work, jobs)
        checks = pool.map_async(clear_of_trays, [(t, banks[t, s]["states"][i:i + 400], a.fine_families, a.tol)
                                                 for t in tasks for s in per
                                                 for i in range(0, len(banks[t, s]["states"]), 400)])
        got, stats = {}, {}
        for k, (t, s, j, S, lv, tries, el) in enumerate(tray_res, 1):
            got.setdefault((t, s), []).append((j, S, lv))
            st = stats.setdefault((t, s), dict(n=0, attempts=0, cpu_s=0.0))
            st["n"] += len(S); st["attempts"] += tries; st["cpu_s"] += round(el, 1)
            if k % 20 == 0:
                print(f"{k}/{len(jobs)} tray jobs, {time.time() - t0:.0f} s", flush=True)
        oks = {}
        for t, ok in checks.get():
            oks.setdefault(t, []).append(ok)
    for t in tasks:
        k = 0
        for s in per:
            b = banks[t, s]
            ok = np.concatenate(oks[t][k:k + -(-len(b["states"]) // 400)])
            k += -(-len(b["states"]) // 400)
            S, F, L = b["states"][ok], b["family"][ok], b["level"][ok]
            dropped = {FAMILIES[f]: int(n) for f, n in zip(*np.unique(b["family"][~ok], return_counts=True))}
            if (t, s) in got:
                parts = sorted(got[t, s], key=lambda r: r[0])
                St = np.concatenate([p[1] for p in parts])
                S = np.concatenate([S, St]); F = np.concatenate([F, np.full(len(St), TRAY)])
                L = np.concatenate([L, np.concatenate([p[2] for p in parts])])
            if s == "eval" and (out / f"{t}_train.npz").exists():
                overlap = len(row_hashes(S) & row_hashes(np.load(out / f"{t}_train.npz")["states"]))
                assert overlap == 0, f"{t}: {overlap} eval states identical to training states"
            np.savez_compressed(out / f"{t}_{s}.npz", states=S, family=F, level=L)
            meta = dict(task=t, split=s, src=str(src), families=FAMILIES, kit_tray=True, tol=a.tol,
                        dropped_for_trays=dropped, tray=stats.get((t, s)), fine_families=a.fine_families,
                        counts={FAMILIES[f]: int(n) for f, n in zip(*np.unique(F, return_counts=True))})
            (out / f"{t}_{s}.json").write_text(json.dumps(meta, indent=1))
            print(f"{t} {s}: {len(S)} states (dropped {dropped or 0}; tray {meta['counts'].get('tray', 0)})", flush=True)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
