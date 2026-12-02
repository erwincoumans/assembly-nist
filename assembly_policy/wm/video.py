"""Video of a world model next to the engine it was fitted to: held-out episodes of a collect.py log that end in
success, shown as the engine's logged states (left) and the model's open-loop rollout of the same actions from the
same first state (right), with the part's position error (mm) and the step. The model never sees the engine's
states after the first, so its drift shows.

python -m assembly_policy.wm.video --data data/wm/mmp.npz --model runs/wm/long/all/world_model.pt --engine mmp \\
    --out runs/wm/long/all/mmp_vs_model.mp4
"""
from __future__ import annotations

import argparse

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from ..sim.scene import build_xml
from ..sim.tasks import TASKS, scene_pose
from .backend import load_world_model, to_mujoco

FPS, HOLD_S = 25, 1.0       # the control step is 40 ms: real time


def pick_episodes(z, task_names, per_task, max_steps, min_steps, seed):
    """Held-out episodes that end in success: (task name, env, first step, last step, terminal state)."""
    rng = np.random.default_rng(seed)
    state, valid, test, task = z["state"], z["valid"], z["test"], z["task"]
    term = {(int(t), int(n)): (k, z["term_state"][i]) for i, (t, n, k) in
            enumerate(zip(z["term_t"], z["term_n"], z["term_kind"])) if k == 0}
    out = []
    for name in task_names:
        k = list(z["tasks"]).index(name)
        cands = []
        for n in np.nonzero(test & (task == k))[0]:
            starts = [0] + [int(t) + 1 for t in np.nonzero(~valid[:, n])[0][:-1]]
            for s in starts:
                ends = [t for t in range(s, min(s + max_steps, len(valid))) if (t, int(n)) in term]
                if ends and ends[0] - s + 1 >= min_steps:
                    cands.append((int(n), s, ends[0]))
        if not cands:
            print(f"no successful held-out episode of {name}")
            continue
        cands.sort(key=lambda c: c[2] - c[1])
        n, s, t = cands[len(cands) * 3 // 4] if per_task == 1 else cands[rng.integers(len(cands))]
        out.append((name, n, s, t, term[(t, n)][1]))
    return out


@torch.no_grad()
def rollout(model, ck, z, ep, engine_idx, dev):
    """The model's open-loop states along an episode: (steps + 1, 32), as logged (qpos 16, qvel 15, gripper)."""
    name, n, s, t, term_state = ep
    task = torch.tensor([list(ck["tasks"]).index(name)], device=dev)
    eng = None if engine_idx is None else torch.tensor([engine_idx], device=dev)
    logged = np.concatenate([z["state"][s:t + 1, n], term_state[None]])
    x = torch.as_tensor(logged, dtype=torch.float32, device=dev)
    cur = model.frames.from_mujoco(x[:1], task)
    pred = [x[0]]
    for i in range(s, t + 1):
        cur[:, -1] = x[i - s, 31]       # (the logged gripper command, as the engine's environment gives it)
        act = torch.as_tensor(z["action"][i, n][None], dtype=torch.float32, device=dev)
        cur = model(cur, act, task, eng)
        qpos, qvel = to_mujoco(model.frames, cur, task)
        pred.append(torch.cat([qpos, qvel, x[i - s + 1, 31:32][None]], 1)[0])
    return logged, torch.stack(pred).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", default=None, help="of a multi-engine model (default: the first)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="R8,P12,R16,P16")
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--min-steps", type=int, default=40)
    ap.add_argument("--width", type=int, default=400)
    ap.add_argument("--height", type=int, default=300)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(a.device)
    z = np.load(a.data)
    z = {k: z[k] for k in z.files}
    model, ck = load_world_model(a.model, dev)
    engines = ck.get("engines", [None])
    eidx = engines.index(a.engine or engines[0]) if len(engines) > 1 else None
    eps = pick_episodes(z, a.tasks.split(","), 0, a.max_steps, a.min_steps, a.seed)
    runs = [(ep, *rollout(model, ck, z, ep, eidx, dev)) for ep in eps]

    vis = {ep[0]: mujoco.MjModel.from_xml_string(build_xml(ep[0], visual=True)) for ep in eps}
    vd = {t: mujoco.MjData(m) for t, m in vis.items()}
    rend = {t: mujoco.Renderer(m, a.height, a.width) for t, m in vis.items()}
    cams = {}
    for ep, logged, _ in runs:
        t, m, d = ep[0], vis[ep[0]], vd[ep[0]]
        d.qpos[:], d.qvel[:] = logged[0, :16], logged[0, 16:31]
        mujoco.mj_forward(m, d)
        part = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "part")].copy()
        fix = scene_pose(TASKS[t].fixture_scene)[0]
        c = mujoco.MjvCamera()
        c.lookat[:] = 0.5 * (part + fix) + [0.0, 0.0, 0.02]
        c.distance = float(np.clip(1.3 * np.linalg.norm(part - fix) + 0.3, 0.35, 0.95))
        c.azimuth, c.elevation = 150.0, -35.0
        cams[t] = c

    def draw(t, s, label, err=None, color=(255, 255, 255, 255)):
        m, d = vis[t], vd[t]
        d.qpos[:], d.qvel[:] = s[:16], s[16:31]
        mujoco.mj_forward(m, d)
        rend[t].update_scene(d, cams[t])
        img = Image.fromarray(rend[t].render()).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(over)
        txt = label if err is None else f"{label} | part error {err:.1f} mm"
        dr.rectangle([0, 0, int(dr.textlength(txt)) + 10, 16], fill=(15, 17, 22, 140))
        dr.text((5, 2), txt, fill=color)
        return np.asarray(Image.alpha_composite(img, over).convert("RGB"))

    n_frames = max(len(r[1]) for r in runs) + int(HOLD_S * FPS)
    cols = 2 if len(runs) > 1 else 1
    rows = -(-len(runs) // cols)
    video = []
    for f in range(n_frames):
        tiles = []
        for ep, logged, pred in runs:
            k = min(f, len(logged) - 1)
            err = 1000 * np.linalg.norm(pred[k, 9:12] - logged[k, 9:12])
            left = draw(ep[0], logged[k], f"{ep[0]} {a.engine or engines[0]} (logged) step {k}/{len(logged) - 1}")
            right = draw(ep[0], pred[k], "world model (open loop)", err, (255, 200, 120, 255))
            tiles.append(np.concatenate([left, right], 1))
        while len(tiles) < rows * cols:
            tiles.append(np.zeros_like(tiles[0]))
        video.append(np.concatenate([np.concatenate(tiles[r * cols:(r + 1) * cols], 1) for r in range(rows)], 0))
    imageio.mimwrite(a.out, video, fps=FPS, codec="libx264", quality=6, macro_block_size=8)
    print(f"wrote {a.out}: {len(video)} frames; " + ", ".join(
        f"{ep[0]} {len(l) - 1} steps final error {1000 * np.linalg.norm(p[-1, 9:12] - l[-1, 9:12]):.1f} mm"
        for ep, l, p in runs))


if __name__ == "__main__":
    main()
