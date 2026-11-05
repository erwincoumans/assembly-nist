"""The in-hand pose estimator (inhand/model.py, fit by inhand/fit.py) on a real arm: per control step it corrects the
prior PartBelief keeps (where the part was last seen; held, at the grasp locked when the fingers closed) from the arm's
signals since the sighting, as fit.py's build() computes its inputs:

  the prior's pose and the nominal goal relative to the TCP, the newest proprio frame (PolicyRunner.proprio() before
  act()), the previous control step's arm drive torques (measured minus the gravity model, averaged over the step),
  its joint targets' lead (after the force clamp) and gripper command, the belief's grasp flag, the steps since the
  sighting, the task.

The belief itself stays uncorrected (fit.py's prior chain never sees the estimate); the estimate is what the policy
observes. A sighting restarts the estimator's memory. Poses in the simulation's world.
"""
from __future__ import annotations

import numpy as np
import torch

from ..inhand.model import InHandEstimator, relative, rot6
from ..sim.robot import ARM_DOF
from ..sim.scene import TORQUE_LIMIT
from ..sim.tasks import TASKS, goal_pose


class InHandRuntime:
    def __init__(self, path, task, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        if task not in ck["tasks"]:
            raise ValueError(f"{path} was fit on tasks {ck['tasks']}, not {task}")
        self.model = InHandEstimator(ck["in_dim"], ck["hidden"]).to(device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.dev = device
        self.onehot = np.eye(len(ck["tasks"]), dtype=np.float32)[ck["tasks"].index(task)]
        self.goal = np.asarray(goal_pose(TASKS[task])[0], float)
        self.tlim = np.asarray(TORQUE_LIMIT, float)
        self.reset()

    def reset(self):
        """A new episode (its first step counts as a sighting)."""
        self.h, self.age, self.new = None, 0, True
        self.prev = np.zeros(2 * ARM_DOF + 1)            # tau, lead, grip of the previous control step

    def record(self, tau, lead, grip):
        """This control step's drive torques (ARM_DOF, N m, gravity out), targets' lead (ARM_DOF, rad) and gripper
        command (m): the next step's inputs."""
        self.prev = np.concatenate([np.asarray(tau, float) / self.tlim, np.asarray(lead, float), [float(grip)]])

    @torch.no_grad()
    def step(self, prior_p, prior_R, tcp_p, tcp_R, prop, held, sighted):
        """The estimate (p, R) for this step from the belief's prior (p, R), the TCP's pose, the proprio frame
        (PROPRIO_DIM,), the belief's grasp flag and whether the part was sighted this step (the estimate is then the
        sighting)."""
        f = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=self.dev)
        look = bool(sighted) or self.new
        self.age = 0 if look else self.age + 1
        tp, tR = f(tcp_p), f(tcp_R)
        pr_p, pr_R = relative(tp, tR, f(prior_p), f(prior_R))
        g_p = tR.T @ (f(self.goal) - tp)
        x = torch.cat([pr_p, rot6(pr_R), g_p, f(prop), f(self.prev),
                       f([float(held), min(self.age / 100, 3.0)]), f(self.onehot)])[None, None]
        if self.h is not None and look:
            self.h = self.h * 0
        out, self.h = self.model(x, torch.zeros(1, 1, dtype=torch.bool, device=self.dev), self.h)
        self.new = False
        if look:
            return np.asarray(prior_p, float), np.asarray(prior_R, float)
        ep, eR = InHandEstimator.apply(out[0, 0], pr_p, pr_R)
        return (tp + tR @ ep).cpu().numpy().astype(float), (tR @ eR).cpu().numpy().astype(float)
