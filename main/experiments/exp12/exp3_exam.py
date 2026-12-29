"""Exp3 equal-step exam on one online-trained state (a finished Exp1 run or a snapshot).

The run's own mean action is shifted by the same distance, at every step, along its own
critic's action gradient (arm "critic") or along a random direction (arm "random"), and the
return is compared with the unshifted actor from the same start states. A separate arm
measures the critic's value error against returns of the stochastic policy.

    python -m experiments.exp12.exp3_exam --run-dir RUN --output exam.json
"""

import argparse
import json
import math
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from experiments.exp12.envs import _make_one_env
from experiments.exp12.exp3_pilot3_critic import critic_q, policy, squash
from experiments.exp12.exp3_pilot3_load import allow_gpu_checkpoints, env_args
from experiments.exp12.exp3_pilot3_sim import SimPool
from experiments.exp12.online_exp2_pilot import frozen_normalizer
from experiments.exp12.state import latest_state_dir, load_meta
from scale_rl.agents import create_agent
from utils.atomic_io import atomic_write_text

STEPS = (0.02, 0.05, 0.1)  # shift per action dimension, in actions of [-1, 1]
EPISODES = 40
ARMS_TOGETHER = 3  # about 150 MB of memory per simulator: 120 need about 18 GB
FIRST_SEED = 10_000  # evaluation starts, apart from training seeds
ARMS = [("base", 0.0)] + [(k, e) for k in ("critic", "random") for e in STEPS]


def load_run(run_dir, state=None):
    """Config, frozen actor, critic and normalizer of one saved online run.

    state is a snapshot directory; without it the run's finished final state is used.
    """
    run_dir = Path(run_dir).resolve()
    metadata = json.loads((run_dir / "run_metadata.json").read_text())
    cfg = OmegaConf.create(metadata["resolved_config"])
    final = state is None
    if final:
        state = latest_state_dir(run_dir / "state")
        if state is None:
            raise ValueError(f"{run_dir}: no saved state")
        meta = load_meta(state)
        step = meta["interaction_step"]
        # A forked large run of the earlier campaign can end after the budget.
        if step < int(cfg.num_interaction_steps):
            raise ValueError(f"{run_dir}: unfinished run (step {step})")
        rows = [r for r in meta["eval_rows"] if r["interaction_step"] == step]
        saved_eval = [r["return"] for r in rows]
    else:
        state = Path(state).resolve()
        info = json.loads((state / "snapshot.json").read_text())
        step, saved_eval = info["interaction_step"], info["eval_returns"]
    if cfg.agent.critic_use_cdq:
        raise ValueError("twin critics are not supported")
    env = _make_one_env(**env_args(cfg))
    try:
        spaces = env.observation_space, env.action_space
    finally:
        env.close()
    agent = create_agent(*spaces, cfg.agent)
    allow_gpu_checkpoints()
    agent.load_checkpoint(str(state))
    normalize, _ = frozen_normalizer(agent)
    if normalize is None:
        normalize = np.asarray
    sac = getattr(agent, "agent", agent)
    identity = {
        "environment": cfg.env_name,
        "seed": int(cfg.seed),
        "critic": f"D{cfg.agent.critic_num_blocks}W{cfg.agent.critic_hidden_dim}",
        "interaction_step": int(step),
        "point": "final" if final else int(step),
        "state": str(state),
    }
    return dict(
        cfg=cfg,
        identity=identity,
        actor=sac._actor,
        critic=sac._critic,
        alpha=float(sac._temperature()),
        normalize=normalize,
        saved_eval=saved_eval,
    )


def shifted_actions(q, obs, a0, size, is_random, key):
    """Move a0 by `size` per dimension (RMS) along the critic gradient or a random direction."""
    gradient = jax.grad(lambda a: q(obs, a).sum())(a0)
    direction = jnp.where(
        is_random[:, None], jax.random.normal(key, a0.shape), gradient
    )
    norm = jnp.linalg.norm(direction, axis=-1, keepdims=True)
    direction = direction / jnp.maximum(norm, 1e-12)
    step = size[:, None] * math.sqrt(a0.shape[-1]) * direction
    return jnp.clip(a0 + step, -1.0, 1.0)


def make_act(actor, critic):
    q = critic_q(critic)

    @jax.jit
    def act(obs, size, is_random, key):
        a0 = jnp.tanh(policy(actor, obs)[0])
        a = shifted_actions(q, obs, a0, size, is_random, key)
        # Claimed gain of this step, clipped share, and the shift really applied.
        claim = q(obs, a) - q(obs, a0)
        clipped = (jnp.abs(a) >= 1.0).mean(-1)
        applied = jnp.sqrt(((a - a0) ** 2).mean(-1))
        return a, claim, clipped, applied

    return act


def exam_arms(run, episodes, workers, arms=ARMS, together=ARMS_TOGETHER):
    """Every arm from the same start states; `together` arms share the simulators."""
    cfg = run["cfg"]
    act = make_act(run["actor"], run["critic"])
    together = min(together, len(arms))
    count = together * episodes
    seeds = np.tile(FIRST_SEED + np.arange(episodes), together)
    gamma = float(cfg.gamma)
    key = jax.random.PRNGKey(0)
    out = {}
    with SimPool(workers, env_args(cfg), seeds) as pool:
        for first in range(0, len(arms), together):
            group = list(arms[first : first + together])
            padded = group + [("base", 0.0)] * (together - len(group))
            size = jnp.asarray(np.repeat([e for _, e in padded], episodes), "float32")
            is_random = jnp.asarray(
                np.repeat([k == "random" for k, _ in padded], episodes)
            )
            obs = pool.reset()[0]
            names = ("return", "discounted", "claimed", "clipped", "applied", "steps")
            totals = {k: np.zeros(count) for k in names}
            done = np.arange(count) >= len(group) * episodes
            t = 0
            while not done.all():
                z = jnp.asarray(run["normalize"](obs), jnp.float32)
                a, claim, clipped, applied = map(
                    np.asarray, act(z, size, is_random, jax.random.fold_in(key, t))
                )
                obs, reward, terminated, truncated = pool.step(a, ~done)
                for name, value in (
                    ("return", reward),
                    ("discounted", gamma**t * reward),
                    ("claimed", gamma**t * claim),
                    ("clipped", clipped),
                    ("applied", applied),
                    ("steps", 1),
                ):
                    totals[name] += ~done * value
                done |= terminated | truncated
                t += 1
            for i, (kind, eps) in enumerate(group):
                block = slice(i * episodes, (i + 1) * episodes)
                steps = totals["steps"][block]
                out[kind if kind == "base" else f"{kind}_{eps:g}"] = {
                    "returns": totals["return"][block].tolist(),
                    "discounted": totals["discounted"][block].tolist(),
                    "claimed": totals["claimed"][block].tolist(),
                    "clipped": float(np.mean(totals["clipped"][block] / steps)),
                    "applied": float(np.mean(totals["applied"][block] / steps)),
                }
    return out


def soft_returns(rewards, log_probs, gamma, alpha, starts, horizon):
    """Truncated soft return from each of the first `starts` steps; [time, episode] arrays.

    Matches the critic's target: the entropy term of the first action is not included.
    """
    discount = gamma ** np.arange(horizon)
    bonus = np.where(np.arange(horizon)[:, None] > 0, -alpha, 0.0)
    return np.stack(
        [
            discount @ (rewards[t : t + horizon] + bonus * log_probs[t : t + horizon])
            for t in range(starts)
        ]
    )


def value_error(run, episodes, workers, decisions=None):
    """Critic value against the simulator, on the stochastic policy's own states."""
    cfg = run["cfg"]
    gamma = float(cfg.gamma)
    horizon = math.ceil(math.log(0.01) / math.log(gamma))  # tail weight below 1%
    actor, q = run["actor"], critic_q(run["critic"])

    @jax.jit
    def sample(obs, key):
        mean, std = policy(actor, obs)
        action, log_prob = squash(mean, std, jax.random.normal(key, mean.shape))
        return action, log_prob, q(obs, action)

    seeds = FIRST_SEED + np.arange(episodes)
    rewards, log_probs, values, alive = [], [], [], []
    ended = np.zeros(episodes, bool)
    key = jax.random.PRNGKey(1)
    with SimPool(workers, env_args(cfg), seeds, lifted=True) as pool:
        obs = pool.obs
        decisions = decisions or pool.episode_decisions
        for t in range(decisions + horizon):
            z = jnp.asarray(run["normalize"](obs), jnp.float32)
            a, log_prob, value = map(np.asarray, sample(z, jax.random.fold_in(key, t)))
            obs, reward, terminated, truncated = pool.step(a)
            if np.any(truncated & ~terminated):
                raise RuntimeError("a time limit ended an episode in the value horizon")
            # After a real termination the target does not bootstrap: all zero.
            alive.append(~ended)
            rewards.append(reward * float(cfg.env.reward_scale) * ~ended)
            log_probs.append(log_prob * ~ended)
            values.append(value)
            ended = ended | terminated
    returns = soft_returns(
        np.array(rewards),
        np.array(log_probs),
        gamma,
        run["alpha"],
        decisions,
        horizon,
    )
    keep = np.array(alive[:decisions])
    return value_summary(np.array(values[:decisions])[keep], returns[keep], horizon)


def value_summary(values, returns, horizon):
    error = values - returns
    return {
        "mse": float(np.mean(error**2)),
        "bias": float(np.mean(error)),
        "return_mean": float(returns.mean()),
        "return_variance": float(returns.var()),
        "mse_over_variance": float(np.mean(error**2) / max(returns.var(), 1e-12)),
        "states": int(error.size),
        "horizon": horizon,
    }


def matches_saved_eval(base, saved):
    """Loading check: the reloaded actor should score like the run's own last evaluation."""
    if len(saved) < 2:
        return None
    base, saved = np.asarray(base), np.asarray(saved)
    error = math.sqrt(base.var(ddof=1) / len(base) + saved.var(ddof=1) / len(saved))
    allowed = 3 * error + 0.05 * abs(saved.mean())
    return bool(abs(base.mean() - saved.mean()) <= allowed)


def exam(run_dir, output, state=None, episodes=EPISODES, workers=0, decisions=None):
    run = load_run(run_dir, state)
    workers = workers or len(os.sched_getaffinity(0))
    arms = exam_arms(run, episodes, workers)
    record = {
        "identity": run["identity"],
        "gamma": float(run["cfg"].gamma),
        "alpha": run["alpha"],
        "steps": list(STEPS),
        "arms": arms,
        "value": value_error(run, episodes, workers, decisions),
        "saved_eval": run["saved_eval"],
        "matches_saved_eval": matches_saved_eval(
            arms["base"]["returns"], run["saved_eval"]
        ),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(output, json.dumps(record))
    print(
        f"[exam] {run['identity']['environment']} {run['identity']['critic']} "
        f"seed {run['identity']['seed']} step {run['identity']['interaction_step']}: "
        f"base {np.mean(arms['base']['returns']):.1f}, "
        f"matches saved eval: {record['matches_saved_eval']}",
        flush=True,
    )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--state", help="snapshot directory; default: final state")
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    exam(args.run_dir, args.output, args.state, args.episodes, args.workers)


if __name__ == "__main__":
    main()
