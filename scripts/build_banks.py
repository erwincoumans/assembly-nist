"""Build the reset banks: for every task, equal numbers of the five reset families (loose, pickup, transport,
partial, near-mating), a training bank and a disjoint evaluation bank.

python scripts/build_banks.py                              # all 20 tasks, 640 train + 128 eval per (task, family)
python scripts/build_banks.py --tasks R8+N12 --workers 32  # a subset (e.g. one Slurm array task per task)
python scripts/build_banks.py --chunk 16                   # jobs of 16 states, all tasks in one queue (no idle workers)

Output: <out>/<task>_{train,eval}.npz with arrays states (full MuJoCo physics state), family, level, and a .json
with generation statistics. Seeds are namespaced by (task, split, family, job), so train and eval banks never
share generator streams; the eval bank is also checked to share no state with the train bank. Without --chunk a
(task, family) is one job per worker (the banks as built so far); a task's few slowest jobs then leave the other
workers idle, so --chunk splits it into jobs of that many states, queued with every task's, the slowest families first.
The robot's families for the stiff-contact physics: robot_spec.py (bank_fine_families).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assembly_policy.sim.resets import FAMILIES, ResetGenerator, families_for  # noqa: E402
from assembly_policy.sim.scene import PhysicsConfig  # noqa: E402
from assembly_policy.sim.robot_spec import ROBOT  # noqa: E402
from assembly_policy.sim.tasks import BANK_DIR, TASKS, resolve_tasks  # noqa: E402


GIVE_UP = 40    # attempts without a state after which a job gives its family up (ResetGenerator.generate)


def seed_for(*keys):
    return int.from_bytes(hashlib.sha256("/".join(map(str, keys)).encode()).digest()[:8], "little")


def work(args):
    task, split, fam, worker, n, fine, kit = args
    movable = kit == "movable"
    g = ResetGenerator(task, PhysicsConfig(fine_families=fine, kit_tray=bool(kit) and not movable, movable_tray=movable),
                       seed=seed_for("assemblenist_v1", task, split, fam, worker) + (1 if movable else 0))
    t0 = time.time()
    S, tries = g.generate(fam, n, give_up=GIVE_UP)
    trays = np.asarray(g.trays, float).reshape(-1, 4) if movable else None
    return task, split, fam, worker, S, np.asarray(g.levels), tries, time.time() - t0, trays


def row_hashes(S):
    return {hashlib.sha1(np.round(s[1:], 9).tobytes()).hexdigest() for s in S}


def jobs_for(task, split, per_family, workers, chunk, fine, kit=False):
    jobs = []
    if kit != "movable":
        kit = kit or bool(TASKS[task].slot)     # (a disassembly task's goal is in a tray)
    for fam in families_for(task, kit == "movable"):    # (in the fixed trays: scripts/add_tray_banks.py)
        if chunk:
            per = [min(chunk, per_family - i) for i in range(0, per_family, chunk)]
        else:
            per = [per_family // workers + (i < per_family % workers) for i in range(workers)]
        jobs += [(task, split, fam, w, n, fine, kit) for w, n in enumerate(per) if n > 0]
    return jobs


def write(task, split, per_family, res, out, fine, wall, workers):
    """One bank from its jobs' results."""
    states, fams, levels, trays, stats = [], [], [], [], {}
    for _, _, fam, w, S, lv, tries, el, tr in sorted(res, key=lambda r: (FAMILIES.index(r[2]), r[3])):
        states.append(S); fams.append(np.full(len(S), FAMILIES.index(fam))); levels.append(lv)
        if tr is not None:
            trays.append(tr)
        st = stats.setdefault(fam, dict(n=0, attempts=0, cpu_s=0.0))
        st["n"] += len(S); st["attempts"] += tries; st["cpu_s"] += round(el, 1)
    S, F, Lv = np.concatenate(states), np.concatenate(fams), np.concatenate(levels)
    if split == "eval" and (out / f"{task}_train.npz").exists():
        overlap = len(row_hashes(S) & row_hashes(np.load(out / f"{task}_train.npz")["states"]))
        assert overlap == 0, f"{overlap} eval states identical to training states"
    extra = {}
    if trays:       # the movable tray's pose per state, [x, y, yaw, base_z] (movable_tray.TrayPose)
        extra["tray"] = np.concatenate(trays)
        assert len(extra["tray"]) == len(S)
    np.savez_compressed(out / f"{task}_{split}.npz", states=S, family=F, level=Lv, **extra)
    meta = dict(task=task, split=split, per_family=per_family, families=FAMILIES, fine_families=fine, stats=stats,
                wall_s=round(wall, 1), workers=workers)
    (out / f"{task}_{split}.json").write_text(json.dumps(meta, indent=1))
    none = [f for f, st in stats.items() if st["n"] == 0]
    print(f"{task} {split}: {len(S)} states in {meta['wall_s']:.0f} s" + (f" (none of {none})" if none else ""),
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="all20")
    ap.add_argument("--per-family", type=int, default=640, help="training states per (task, family)")
    ap.add_argument("--eval-per-family", type=int, default=128, help="evaluation states per (task, family)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4)))
    ap.add_argument("--out", default=str(BANK_DIR))
    ap.add_argument("--fine-families", default=ROBOT.bank_fine_families,
                    help="families built with the stiff-contact physics (the robot's default: robot_spec.py)")
    ap.add_argument("--kit-tray", action="store_true", help="the kitting trays in every task's scene (kit_tray.py)")
    ap.add_argument("--movable-tray", action="store_true",
                    help="the movable tray (movable_tray.py) at a random place per state, saved as the bank's 'tray' array; "
                         "the board as the real one; the tray family for R16, P16 and Gl")
    ap.add_argument("--chunk", type=int, default=0, help="states per job, all tasks in one queue (0: a job per worker)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.movable_tray:
        assert not a.kit_tray, "--kit-tray or --movable-tray"
        a.kit_tray = "movable"
    t0 = time.time()
    with Pool(a.workers) as pool:
        if not a.chunk:             # task by task
            for task in resolve_tasks(a.tasks):
                for split, n in (("train", a.per_family), ("eval", a.eval_per_family)):
                    t = time.time()
                    res = pool.map(work, jobs_for(task, split, n, a.workers, 0, a.fine_families, a.kit_tray), chunksize=1)
                    write(task, split, n, res, out, a.fine_families, time.time() - t, a.workers)
            return
        per = {"train": a.per_family, "eval": a.eval_per_family}
        jobs = [j for task in resolve_tasks(a.tasks) for split in per
                for j in jobs_for(task, split, per[split], a.workers, a.chunk, a.fine_families, a.kit_tray)]
        need = {}
        for j in jobs:
            need[j[:2]] = need.get(j[:2], 0) + 1
        slow_first = {"near": 0, "partial": 1, "pickup": 2, "board": 3, "inhand": 4, "loose": 5}
        jobs.sort(key=lambda j: slow_first.get(j[2], 5))
        got, written = {}, set()
        for k, r in enumerate(pool.imap_unordered(work, jobs), 1):
            got.setdefault(r[:2], []).append(r)
            if k % 50 == 0:
                print(f"{k}/{len(jobs)} jobs, {time.time() - t0:.0f} s", flush=True)
            # a bank when all its jobs are in (an eval bank after its train bank: their overlap check)
            for key in [key for key in got if len(got[key]) == need[key]]:
                if key in written:      # (an eval bank written with its train bank, just before)
                    continue
                task, split = key
                if split == "eval" and (task, "train") in need and (task, "train") not in written:
                    continue
                write(task, split, per[split], got.pop(key), out, a.fine_families, time.time() - t0, a.workers)
                written.add(key)
                if split == "train" and len(got.get((task, "eval"), [])) == need.get((task, "eval")):
                    write(task, "eval", per["eval"], got.pop((task, "eval")), out, a.fine_families,
                          time.time() - t0, a.workers)
                    written.add((task, "eval"))


if __name__ == "__main__":
    main()
