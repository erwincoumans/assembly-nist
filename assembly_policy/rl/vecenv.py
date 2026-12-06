"""Auto-resetting vector environments with a learner-side reset provider (Algorithm 1).

Both implementations expose:
  observe() -> compact obs dict (post-reset)
  step(action) -> reward, done, info, final_obs (pre-reset obs rows of done envs), finished_entry
where finished_entry[i] is the bank entry of the episode that just ended in env i (for the
sampler update). Each env always holds a pre-sampled `next` entry, drawn by the provider after
the previous step's outcomes were recorded; on termination the env resets to it immediately.

LocalVecEnv runs BatchedAssemblyEnv in-process. RemoteVecEnv runs slices on worker processes or
jobs (one TCP round trip per control step), see remote.py. GpuVecEnv runs a GPU backend (sim/gpu), whose
environments keep their task: the provider draws each one's next entry from its own task's.
"""
from __future__ import annotations

import numpy as np

from ..sim.env import BatchedAssemblyEnv, EnvConfig

OBS_KEYS = ("proprio", "task", "tcp_p", "tcp_R", "part_p", "part_q", "finger")
INFO_KEYS = ("success", "safety", "timeout", "d_asm", "cost", "unstable")


class LocalVecEnv:
    def __init__(self, task_names, n_envs, ecfg: EnvConfig, provider, t0=None):
        # provider(k, finished_entries=None, outcomes=None) -> (entries, states, tasks); it records the
        # finished episodes' outcomes in the sampler before drawing k new entries.
        self.provider = provider
        self.env = BatchedAssemblyEnv(task_names, np.zeros(n_envs, dtype=np.int64), ecfg)
        self.N, self.horizon = n_envs, self.env.horizon
        e, s, t = provider(n_envs)
        self.entry = e
        self.env.set_states(np.arange(n_envs), s, t)
        self.next_entry, self.next_state, self.next_task = provider(n_envs)
        if t0 is not None:
            self.env.t[:] = t0

    def observe(self):
        return self.env.observe()

    def step(self, action):
        ep_len = self.env.t + 1
        r, done, info = self.env.step(action)
        ids = np.nonzero(done)[0]
        final_obs = None
        finished = self.entry[ids].copy()
        if len(ids):
            o = self.env.observe()
            final_obs = {k: o[k][ids] for k in OBS_KEYS + (("tray",) if "tray" in o else ())}   # (the movable tray's poses)
            self.env.set_states(ids, self.next_state[ids], self.next_task[ids])
            self.entry[ids] = self.next_entry[ids]
            e, s, t = self.provider(len(ids), finished, info["success"][ids])
            self.next_entry[ids], self.next_state[ids], self.next_task[ids] = e, s, t
        info["ep_len"] = ep_len
        info["valid"] = np.ones(self.N, bool)
        return r, done, info, final_obs, finished

    def alive_mask(self):
        return np.ones(self.N, bool)

    def close(self):
        self.env.close()


def split_tasks(n_envs, n_tasks, share=None):
    """The task of each of n_envs environments: an equal share of every task (the first ones one more), or with
    share ({task index: fraction of the environments}) those tasks' fractions and equal shares of the rest. The
    tasks are interleaved, so that contiguous blocks of environments (MultiGpuVecEnv's) have about the same mix."""
    if not share:
        return np.arange(n_envs) % n_tasks
    n = np.zeros(n_tasks, np.int64)
    for k, f in share.items():
        n[k] = int(round(f * n_envs))
    rest = [k for k in range(n_tasks) if k not in share]
    assert n.sum() <= n_envs and (rest or n.sum() == n_envs), "task shares exceed the environments"
    left = n_envs - n.sum()
    for i, k in enumerate(rest):
        n[k] = left // len(rest) + (i < left % len(rest))
    pos = np.concatenate([(np.arange(c) + 0.5) / c for c in n])
    task = np.repeat(np.arange(n_tasks), n)
    return task[np.argsort(pos, kind="stable")]


class GpuVecEnv(LocalVecEnv):
    """LocalVecEnv on a GPU backend (sim/gpu.make_env): task_of_env fixes each environment's task, and
    provider(k, finished, outcomes, tasks=...) draws the next entries within those tasks.

    The finished environments restart from the entries drawn for them before (next_state); the provider records their
    outcomes and draws their next ones while the next step's physics runs (overlap_provider; the same calls in the
    same order, only later; flush() makes them now), not while the device waits. step takes torch actions too."""

    takes_torch = True

    def __init__(self, backend, task_names, task_of_env, ecfg: EnvConfig, provider, t0=None, overlap_provider=True,
                 **backend_kw):
        from ..sim.gpu import make_env
        self.provider = provider
        self.overlap_provider = overlap_provider
        self._pending = None            # (ids, finished entries, outcomes) for the provider
        self.task_of_env = np.asarray(task_of_env, dtype=np.int64)
        n_envs = len(self.task_of_env)
        self.env = make_env(backend, task_names, self.task_of_env, ecfg, **backend_kw)
        self.N, self.horizon = n_envs, self.env.horizon
        e, s, t = provider(n_envs, tasks=self.task_of_env)
        self.entry = e
        self.env.set_states(np.arange(n_envs), s, t)
        self.next_entry, self.next_state, self.next_task = provider(n_envs, tasks=self.task_of_env)
        if t0 is not None:
            self.env.t[:] = t0

    def observe(self):
        return self.env.observe_torch()

    def step(self, action):
        return self.finish(*self.simulate(action))

    def simulate(self, action):
        """The physics of a step (no provider calls unless overlap_provider: else safe in a thread of its own, see
        MultiGpuVecEnv)."""
        ep_len = self.env.t + 1
        return (ep_len,) + tuple(self.env.step(action, during=self.flush if self.overlap_provider else None))

    def flush(self):
        """The provider's pending calls (the last finished environments' outcomes and next entries)."""
        if self._pending is None:
            return
        ids, finished, outcomes = self._pending
        self._pending = None
        e, s, t = self.provider(len(ids), finished, outcomes, tasks=self.task_of_env[ids])
        self.next_entry[ids], self.next_state[ids], self.next_task[ids] = e, s, t

    def finish(self, ep_len, r, done, info):
        """The resets after a step: the finished environments' final observations, their next starts."""
        self.flush()
        ids = np.nonzero(done)[0]
        final_obs = None
        finished = self.entry[ids].copy()
        if len(ids):
            o = self.env.observe_torch()
            final_obs = {k: o[k][ids] for k in OBS_KEYS + (("tray",) if "tray" in o else ())}   # (the movable tray's poses)
            self.env.set_states(ids, self.next_state[ids], self.next_task[ids])
            self.entry[ids] = self.next_entry[ids]
            self._pending = (ids, finished, info["success"][ids])
            if not self.overlap_provider:
                self.flush()
        info["ep_len"] = ep_len
        info["valid"] = np.ones(self.N, bool)
        return r, done, info, final_obs, finished


class MultiGpuVecEnv:
    """GpuVecEnv over several GPUs: the environments in contiguous blocks, one GpuVecEnv per device, stepped at once
    (a thread each; the simulators release the GIL), the resets after, in turn (the provider is not thread-safe).
    Observations and final observations are gathered on the first device's (the learner's, by default).
    mix: further simulators, (backend, device, options, share of the environments) each, in blocks of their own after
    the main backend's (whose environments are split equally over the devices); the tasks are interleaved
    (split_tasks), so that every block has about the same mix of them. They step after the main backend's blocks, not
    alongside them: two simulators' CUDA graph captures in one process may not overlap."""

    def __init__(self, backend, task_names, task_of_env, ecfg: EnvConfig, provider, t0=None, devices=("cuda:0",),
                 gather="cuda:0", mix=(), **backend_kw):
        import torch
        from concurrent.futures import ThreadPoolExecutor
        task_of_env = np.asarray(task_of_env, dtype=np.int64)
        self.N = len(task_of_env)
        n_mix = [int(round(m[3] * self.N)) for m in mix]
        specs = [(backend, d, backend_kw, b) for b, d in zip(np.array_split(np.arange(self.N - sum(n_mix)), len(devices)), devices)]
        start = self.N - sum(n_mix)
        for (be, d, kw, _), n in zip(mix, n_mix):
            specs.append((be, d, kw, np.arange(start, start + n)))
            start += n
        self.blocks = [s[3] for s in specs]
        self.main = len(devices)
        # (the parts' physics run in threads at once, and the provider is not thread-safe: called in their resets)
        self.parts = [GpuVecEnv(be, task_names, task_of_env[b], ecfg, provider,
                                None if t0 is None else np.asarray(t0)[b], overlap_provider=False, device=d, **kw)
                      for be, d, kw, b in specs]
        self.horizon = self.parts[0].horizon
        self.gather = torch.device(gather)
        self.pool = ThreadPoolExecutor(len(specs))
        self._torch = torch

    def _cat(self, dicts):
        return {k: self._torch.cat([d[k].to(self.gather, non_blocking=True) for d in dicts]) for k in dicts[0]}

    def observe(self):
        return self._cat([p.observe() for p in self.parts])

    takes_torch = True

    def flush(self):
        for p in self.parts:
            p.flush()

    def step(self, action):
        action = action if self._torch.is_tensor(action) else np.asarray(action)
        pairs = list(zip(self.parts, self.blocks))
        sims = list(self.pool.map(lambda pb: pb[0].simulate(action[pb[1]]), pairs[:self.main]))
        sims += [p.simulate(action[b]) for p, b in pairs[self.main:]]
        outs = [p.finish(*sim) for p, sim in zip(self.parts, sims)]
        r = np.concatenate([o[0] for o in outs])
        done = np.concatenate([o[1] for o in outs])
        info = {k: np.concatenate([o[2][k] for o in outs]) for k in outs[0][2]}
        finals = [o[3] for o in outs if o[3] is not None]
        final_obs = self._cat(finals) if finals else None
        finished = np.concatenate([o[4] for o in outs])
        return r, done, info, final_obs, finished

    def alive_mask(self):
        return np.ones(self.N, bool)

    def close(self):
        for p in self.parts:
            p.close()
        self.pool.shutdown()
