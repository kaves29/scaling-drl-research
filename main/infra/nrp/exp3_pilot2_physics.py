"""CPU fixture for environment costs, excluding the first 100 interactions."""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import mujoco
import time
import numpy as np
from experiments.exp12.online_exp2_pilot import _branch_env
from experiments.exp12.replay_exp2_pilot import compose_replay_config
from scale_rl.envs.wrappers.repeat_action import executed_raw_steps


def isolated(model, data, substeps):
    """Fixed controls on independent copies, excluding tasks and wrappers."""

    def trial(threads):
        copies = [copy.copy(data) for _ in range(10)]

        def step(d):
            mujoco.mj_step(model, d, nstep=substeps * 100)
            return (d.qpos.tobytes(), d.qvel.tobytes(), d.act.tobytes())

        start = time.perf_counter()
        if threads == 1:
            states = list(map(step, copies))
        else:
            with ThreadPoolExecutor(threads) as pool:
                states = list(pool.map(step, copies))
        return states, (time.perf_counter() - start) * 1000

    serial, us = trial(1)
    threaded, parallel_us = trial(4)
    return dict(serial_us=us, four_thread_us=parallel_us, equal=serial == threaded)


def measure(name):
    cfg = compose_replay_config(
        dict(environment=name, seed=1, reference_regime="reference_small")
    )
    start = time.perf_counter()
    env = _branch_env(cfg, 1)
    try:
        obs, _ = env.reset()
        setup = time.perf_counter() - start
        a = env.envs[0].unwrapped
        if hasattr(a, "mj_data"):
            data, model, substeps = a.mj_data, a.mj_model, a.frame_skip
        else:
            physics = a._env.physics
            data, model, substeps = physics.data, physics.model, a._env._n_sub_steps
        rng = np.random.default_rng(1)
        episodes, contacts = [], []
        raw = length = 0
        elapsed = 0.0
        for i in range(2100):
            action = rng.uniform(-1, 1, env.action_space.shape).astype(np.float32)
            start = time.perf_counter()
            _, _, term, trunc, _ = env.step(action)
            duration = time.perf_counter() - start
            n = executed_raw_steps(env)
            length += n
            if i >= 100:
                raw += n
                elapsed += duration
                contacts.append(data.ncon)
            if term[0] or trunc[0]:
                episodes.append(length)
                length = 0
        return dict(
            name=name,
            isolated=isolated(
                getattr(model, "ptr", model), getattr(data, "ptr", data), substeps
            ),
            obs=obs.size,
            actions=action.size,
            setup=setup,
            nv=model.nv,
            substeps=substeps,
            contacts=np.mean(contacts),
            episode_mean=np.mean(episodes) if episodes else None,
            episodes=len(episodes),
            raw=raw,
            us_per_raw=elapsed * 1e6 / raw,
        )
    finally:
        env.close()


if __name__ == "__main__":
    for task in ["humanoid-run", "dog-run", "myo-key-turn", "myo-pen-twirl"]:
        print(json.dumps(measure(task)), flush=True)
