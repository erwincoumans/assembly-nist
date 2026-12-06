"""The world model (model.py) as a simulation backend: the environment of sim/gpu/base.py (observations, rewards,
terminations) with the model stepping the state, so that the policy's episodes can be imagined and their success
rates set against the engines':

python -m assembly_policy.evaluate --policy checkpoints/e8192_it12500.pt --backend wm \\
    --backend-kw '{"model": "runs/wm/all/world_model.pt", "engine": "mmp"}'

engine: the engine whose dynamics to imagine, of a model fitted to several (fit.py). The joint velocity limits are
checked at the control steps only (the engines check every substep).
"""
from __future__ import annotations

import mujoco
import numpy as np
import torch

from ..evaluate import env_config
from ..sim.gpu.base import GpuAssemblyEnv, mat_to_quat, quat_to_mat_t
from ..sim.scene import ARM_KD, ARM_KP, TORQUE_LIMIT, VELOCITY_LIMIT, build_xml
from .model import NA, STATE_DIM, S, TaskFrames, WorldModel


def load_world_model(path, device):
    """The fitted model (fit.py) and its checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    tasks = ck["tasks"]
    pol = ck.get("policy") or "checkpoints/e8192_it12500.pt"
    ecfg = env_config(torch.load(pol, map_location="cpu", weights_only=False)["args"])
    frames = TaskFrames(tasks, mujoco.MjModel.from_xml_string(build_xml(tasks[0])), ecfg, device,
                        len(ck.get("engines", [None])), ck.get("features", "base"))
    if ck.get("arch", "mlp") == "gnn":
        from .gnn import GNNWorldModel
        model = GNNWorldModel(frames, ck["model"]["hub_in.mean"].shape[0], ck["gnn"], bool(ck.get("prior", False))).to(device)
    else:
        model = WorldModel(frames, ck["model"]["inp.mean"].shape[0], [int(h) for h in ck["hidden"].split(",")],
                           bool(ck.get("prior", False))).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def to_mujoco(frames, s, task):
    """(..., STATE_DIM) model state -> MuJoCo qpos (..., NQ), qvel (..., NV) (the inverse of TaskFrames.from_mujoco)."""
    G, gp = frames.goal_R[task], frames.goal_p[task]
    shape = s.shape[:-1]
    Rw = G @ s[..., S["R"]].reshape(shape + (3, 3))
    qpos = torch.cat([s[..., S["q"]], s[..., S["f"]], (G @ s[..., S["p"], None])[..., 0] + gp,
                      mat_to_quat(Rw.reshape(-1, 3, 3)).reshape(shape + (4,))], -1)
    w_local = (Rw.transpose(-1, -2) @ (G @ s[..., S["w"], None]))[..., 0]
    qvel = torch.cat([s[..., S["qd"]], s[..., S["fd"]], (G @ s[..., S["v"], None])[..., 0], w_local], -1)
    return qpos, qvel


class WMBackend:
    def __init__(self, task_names, task_of_env, ecfg, device, model, engine=None):
        self.dev = torch.device(device)
        if isinstance(model, torch.nn.Module):      # a live model (wm/online.py: refit while the policy learns in it)
            self.model, ck = model, dict(tasks=model.frames.task_names)
        else:
            self.model, ck = load_world_model(model, self.dev)
        self.frames = self.model.frames
        wm_tasks = list(ck["tasks"])
        self.task = torch.as_tensor([wm_tasks.index(task_names[k]) for k in task_of_env], device=self.dev)
        engines = ck.get("engines", [None])
        if len(engines) > 1:
            self.engine = torch.full_like(self.task, engines.index(engine or engines[0]))
        else:
            self.engine = None
        self.N = len(task_of_env)
        self.mjm = mujoco.MjModel.from_xml_string(build_xml(task_names[0]))
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.dev)
        self.kp, self.kd, self.tlim = f(ARM_KP), f(ARM_KD), f(TORQUE_LIMIT)
        self.vlim = f(VELOCITY_LIMIT) * ecfg.velocity_limit_scale
        self.s = torch.zeros(self.N, STATE_DIM, device=self.dev)
        self.action = None
        self.safety_head = None         # (wm/online.py: the learned probability of a safety failure in a step)
        self._sync()

    def _sync(self):
        self.qpos, self.qvel = to_mujoco(self.frames, self.s, self.task)

    def write(self, ids, qpos, qvel):
        x = torch.cat([qpos, qvel, torch.zeros(len(ids), 1, device=self.dev)], 1)
        self.s[ids] = self.frames.from_mujoco(x, self.task[ids])
        self._sync()

    def begin(self, action, grip_cmd):
        """The step's action and the gripper command before it (WMEnv.step)."""
        self.action = action
        self.s[:, S["g"]] = grip_cmd[:, None]

    @torch.no_grad()
    def simulate(self, ctrl):
        s0 = self.s
        q0, qd0 = self.s[:, S["q"]], self.s[:, S["qd"]]
        new = self.model(self.s, self.action, self.task, self.engine)
        # a blown-up prediction (the policy drove the model off its data) stays put and counts as unsafe
        bad = ~torch.isfinite(new).all(1) | (new[:, S["p"]].abs() > 2).any(1)
        self.s = torch.where(bad[:, None], self.s, new)
        self._sync()
        q, qd = self.s[:, S["q"]], self.s[:, S["qd"]]
        viol = (qd.abs() > self.vlim).any(1) | bad
        if self.safety_head is not None:
            p = torch.sigmoid(self.safety_head(s0, self.action, self.task))
            viol = viol | (torch.rand_like(p) < p)
        # the engines report the PD torque's mean over the control step (trapezoid over the substeps); the step's end
        # alone underestimates it (the new target's lead is largest at the start), which inflates the TCP force inferred
        # from it (env.py force_limit): on MMP's own N12 trajectories, 69% of episodes then exceed the limit (5% with
        # MMP's torque, 8% with this trapezoid of the start and end states)
        pd = lambda q_, qd_: torch.minimum(torch.maximum(self.kp * (ctrl[:, :NA] - q_) - self.kd * qd_, -self.tlim), self.tlim)
        tau = 0.5 * (pd(q0, qd0) + pd(q, qd))
        return viol, tau

    def close(self):
        pass


class WMEnv(GpuAssemblyEnv):
    def step(self, action, during=None):
        a = torch.as_tensor(np.asarray(action) if not torch.is_tensor(action) else action, dtype=torch.float32,
                            device=self.dev)
        self.backend.begin(a, self.grip_cmd)
        return super().step(a, during)


def make_wm_env(task_names, task_of_env, ecfg, device="cuda:0", model=None, engine=None):
    backend = WMBackend(task_names, task_of_env, ecfg, device, model, engine)
    return WMEnv(backend, task_names, task_of_env, ecfg, backend.mjm, device)
