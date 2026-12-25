"""Step many seeded simulators on all CPU cores, with exact forks for paired rollouts."""

import multiprocessing
import traceback

from gymnasium.wrappers import TimeLimit
import mujoco
import numpy as np

from experiments.exp12.envs import _make_one_env


def _time_limits(env):
    while env is not env.unwrapped:
        if isinstance(env, TimeLimit):
            yield env
        env = env.env


class _Slot:
    """One simulator at its seeded start; stops changing once its episode has ended."""

    def __init__(self, env_kwargs, seed, lifted):
        self.env = _make_one_env(**env_kwargs, seed=seed)
        self.dmc = env_kwargs["env_type"] == "dmc"
        limits = list(_time_limits(self.env))
        raw_steps = min(limit._max_episode_steps for limit in limits)
        repeat = env_kwargs["action_repeat"]
        self.episode_decisions = -(-raw_steps // repeat)
        if lifted:
            for limit in limits:
                limit._max_episode_steps = 10**9
            if self.dmc:
                self.env.unwrapped._env._step_limit = float("inf")
        obs, _ = self.env.reset()
        self.start = self.env.restore_state()
        self._set(obs)

    def _set(self, obs, reward=0.0, terminated=False, truncated=False):
        self.obs = np.asarray(obs, self.env.observation_space.dtype)
        self.last = self.obs, float(reward), bool(terminated), bool(truncated)

    def reset(self):
        self._set(self.env.restore(self.start))

    def step(self, action):
        _, _, terminated, truncated = self.last
        if terminated or truncated:
            self._set(self.obs, 0.0, terminated, truncated)
        else:
            self._set(*self.env.step(action)[:4])

    def fork_from(self, other):
        if self.dmc:
            # All per-episode state of these tasks is in MjData and the step counter.
            source, target = other.env.unwrapped._env, self.env.unwrapped._env
            mujoco.mj_copyData(
                target.physics.data.ptr,
                target.physics.model.ptr,
                source.physics.data.ptr,
            )
            target._step_count = source._step_count
            target._reset_next_step = source._reset_next_step
        else:
            # MyoSuite randomises task parameters outside MjData, so replay instead.
            self.env.restore(other.env.restore_state())
        self._set(*other.last)


def _serve(pipe, env_kwargs, lifted):
    slots = []
    try:
        while (message := pipe.recv()) is not None:
            command, args = message
            if command == "build":
                for slot in slots:
                    slot.env.close()
                slots = [_Slot(env_kwargs, seed, lifted) for seed in args]
            elif command == "reset":
                for slot in slots:
                    slot.reset()
            elif command == "step":
                for slot, action, active in zip(slots, *args):
                    if active:
                        slot.step(action)
            elif command == "fork":
                for source, target in args:
                    slots[target].fork_from(slots[source])
            spaces = [(s.env.action_space.shape[0], s.episode_decisions) for s in slots]
            pipe.send(([slot.last for slot in slots], spaces))
    except EOFError:
        pass
    except Exception:
        pipe.send(traceback.format_exc())


class SimPool:
    """Slot i simulates seed i. Forks stay inside consecutive groups of `group` slots."""

    def __init__(self, workers, env_kwargs, seeds, *, group=1, lifted=False):
        groups = np.arange(len(seeds)).reshape(-1, group)
        self.blocks = [
            block.ravel()
            for block in np.array_split(groups, min(workers, len(groups)))
        ]
        env_kwargs = {k: v for k, v in env_kwargs.items() if k != "seed"}
        context = multiprocessing.get_context("spawn")
        self.pipes, self.processes = [], []
        for _ in self.blocks:
            here, there = context.Pipe()
            process = context.Process(
                target=_serve, args=(there, env_kwargs, lifted), daemon=True
            )
            process.start()
            there.close()
            self.pipes.append(here)
            self.processes.append(process)
        self.build(seeds)

    def _call(self, command, arguments):
        for pipe, args in zip(self.pipes, arguments):
            pipe.send((command, args))
        replies = [pipe.recv() for pipe in self.pipes]
        for reply in replies:
            if isinstance(reply, str):
                raise RuntimeError(f"simulator worker failed:\n{reply}")
        rows = [row for last, _ in replies for row in last]
        self.action_dim, self.episode_decisions = replies[0][1][0]
        obs, reward, terminated, truncated = map(np.array, zip(*rows))
        self.obs = obs
        return obs, reward, terminated, truncated

    def build(self, seeds):
        """Fresh simulators for new seeds in the same slots."""
        if len(seeds) != sum(map(len, self.blocks)):
            raise ValueError("one seed per slot is required")
        return self._call("build", [[int(seeds[i]) for i in b] for b in self.blocks])

    def reset(self):
        return self._call("reset", [None] * len(self.blocks))

    def step(self, actions, active=None):
        if active is None:
            active = np.ones(len(actions), bool)
        return self._call("step", [(actions[b], active[b]) for b in self.blocks])

    def fork(self, pairs):
        """Copy the complete simulator state of slot source into slot target."""
        arguments = [
            [(s - b[0], t - b[0]) for s, t in pairs if s in b] for b in self.blocks
        ]
        return self._call("fork", arguments)

    def close(self):
        for pipe, process in zip(self.pipes, self.processes):
            try:
                pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
