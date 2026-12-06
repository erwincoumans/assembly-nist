"""train.py's PPO learner in plain CUDA (train.py --learner cuda): Metamorphysics' MMP_PPO_SimBa (the SimBa actor-critic's
forward and backward passes, the loss, the adaptive learning rate, gradient clipping and Adam as kernels and cuBLASLt /
CUTLASS GEMMs; examples/Metamorphysics/python/go2/mmp_ppo/ of a metamorphysics checkout, built with nvcc on first use).

The learner keeps the parameters, Adam's state, the proprio normalization and the rollout on the device; the trainer's
ActorCritic and torch.optim.Adam stay as its checkpoint format (sync_to_torch before a save, from_torch after a load),
so checkpoints, evaluation and --init-from are unchanged. The rollout's policy (normalization update, both networks,
the Gaussian's sample), the observations' point clouds (rl/obs.py PointTables' arithmetic), the time-out bootstrap values,
GAE and the update run in the library; the environments' observations themselves are still built in torch.

Where the library is: $MMP_PPO_DIR (the directory holding mmp_ppo/), $MMP_PYTHON_DIR/go2, or a metamorphysics checkout
beside this repository's parents (as sim/gpu/mmp_env.py finds Metamorphysics' examples).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch


def import_simba():
    try:
        from mmp_ppo.simba import SimBaConfig, SimBaPPO
        return SimBaConfig, SimBaPPO
    except ImportError:
        pass
    guess = [os.environ.get("MMP_PPO_DIR", "")]
    if os.environ.get("MMP_PYTHON_DIR"):
        guess.append(str(Path(os.environ["MMP_PYTHON_DIR"]) / "go2"))
    guess += [str(p / "metamorphysics/examples/Metamorphysics/python/go2") for p in Path(__file__).resolve().parents]
    for d in guess:
        if d and (Path(d) / "mmp_ppo" / "simba.py").exists():
            sys.path.insert(0, d)
            from mmp_ppo.simba import SimBaConfig, SimBaPPO
            return SimBaConfig, SimBaPPO
    raise ImportError("train.py --learner cuda needs Metamorphysics' mmp_ppo (examples/Metamorphysics/python/go2/mmp_ppo): "
                      "set MMP_PPO_DIR to the directory that holds it")


class CudaLearner:
    """MMP_PPO_SimBa for a trainer's model and options (a: train.py's arguments)."""

    def __init__(self, model, n_pts, proprio_dim, act_dim, a, device):
        SimBaConfig, SimBaPPO = import_simba()
        precision = getattr(a, "learner_precision", "tf32")
        self.cfg = SimBaConfig(num_envs=a.envs, num_steps=a.steps, n_pts=n_pts, proprio_dim=proprio_dim, act_dim=act_dim,
                               epochs=a.epochs, minibatches=a.minibatches, micro_batch=a.micro_batch, clip=a.clip,
                               gamma=a.gamma, lam=a.lam, vf_coef=a.vf_coef, ent_coef=a.ent, lr=a.lr, max_grad=a.max_grad,
                               desired_kl=a.desired_kl, log_std_min=model.log_std_min, log_std_max=model.log_std_max,
                               tf32=precision == "tf32", epi=precision == "tf32")
        self.dev = torch.device(device)
        self.L = SimBaPPO(self.cfg, seed=a.seed, device=self.dev.index)
        self.N, self.T = a.envs, a.steps

    def from_torch(self, model, opt, lr):
        """The model's parameters and normalization, the optimizer's moments and step, the learning rate."""
        self.L.load_model(model)
        self.L.load_adam(opt, model)
        self.L.set_lr(lr)

    def sync_to_torch(self, model, opt):
        """Writes the learner's state into the model and the optimizer (for checkpoints)."""
        self.L.store_model(model)
        self.L.store_adam(opt, model)

    def std_mean(self):
        return float(self.L.std().mean())

    # rollout
    def begin(self, iteration):
        self.L.begin_rollout(iteration)
        self.valid_count = 0
        self.all_valid = True
        self.valid = []

    def act(self, t, pts, prop, alive=None):
        """The normalization's update (on the alive rows), then the policy's sampled actions (a device tensor the
        learner reuses) and row t of the rollout."""
        self.L.norm_update(prop.contiguous(), None if alive is None or alive.all() else
                           torch.as_tensor(alive, device=self.dev))
        return self.L.act(t, pts.contiguous(), prop.contiguous())

    def points(self, tables, ob):
        """rl/obs.py PointTables(...) of the observation rows ob, in CUDA."""
        if not hasattr(self, "_pick"):
            self._pick = bool(tables.tray_frame.any())
        if self._pick and ob.get("tray") is None:
            raise AssertionError("pick-up tasks need the tray's poses (env.tray) in the observation")
        return self.L.points(tables, ob)

    def value(self, pts, prop):
        return self.L.value(pts.contiguous(), prop.contiguous())

    def store(self, t, r, done, valid):
        """Step t's rewards (numpy or a device tensor, with penalties and time-out bootstraps), done and valid flags
        (numpy bool)."""
        rew = torch.as_tensor(r, dtype=torch.float32, device=self.dev)
        dn = torch.as_tensor(done | ~valid, dtype=torch.float32, device=self.dev)
        vl = torch.as_tensor(valid, dtype=torch.uint8, device=self.dev)
        self.L.store(t, rew, dn, vl)
        self.valid.append(valid)
        self.valid_count += int(valid.sum())
        self.all_valid = self.all_valid and bool(valid.all())

    def finish(self, last_v):
        """GAE from the last observation's values; returns the number of valid transitions."""
        self.L.returns(last_v.contiguous())
        return self.valid_count

    def update(self):
        """The PPO update on the rollout: {pi, vf, ent, kl} (minibatch means) and the learning rate after it."""
        keep = None
        if not self.all_valid:
            keep = torch.as_tensor(np.flatnonzero(np.stack(self.valid).reshape(-1)).astype(np.int32), device=self.dev)
        logs = self.L.update(self.valid_count, keep)
        lr = logs.pop("lr")
        return logs, lr
