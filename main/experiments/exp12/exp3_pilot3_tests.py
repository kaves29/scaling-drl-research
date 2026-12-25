"""Exp3 Pilot 3: the price of noise (Test A) and the line/brakes swap (Test B)."""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments.exp12.exp3_pilot3_critic import critic_q, policy, squash
from experiments.exp12.exp3_pilot3_load import env_args
from experiments.exp12.exp3_pilot3_sim import SimPool
from experiments.exp12.online_exp2_pilot import _seed

NOISES = (0.5, 1.0, 1.25)
APPROVED_DISCOUNTS = (0.99,)
CLAIM_CHUNK = 128


@dataclass(frozen=True)
class Budget:
    """Frozen by the owner before any result; tests use smaller values."""

    episodes: int = 100
    starts_per_episode: int = 8
    decisions: int = 460
    actions: int = 64
    batch_episodes: int = 25  # memory only: 4 simulators each
    updates: int = 2000
    saves: tuple = (200, 500, 1000, 2000)
    main_update: int = 1000
    batch_size: int = 256
    slope_samples: int = 64
    chunk: int = 100  # updates per compiled call
    evaluation_episodes: int = 40
    policies_per_round: int = 2  # memory only
    path_states: int = 2560


class Rule(NamedTuple):
    """How each simulator picks its action from the stacked actors."""

    mean: np.ndarray  # actor supplying the average action
    std: np.ndarray  # actor supplying the noise
    noise: np.ndarray  # noise multiplier; 0 is the average action
    move: np.ndarray  # share of the way from actor 0's average action


def one_actor(noise):
    noise = np.asarray(noise, np.float32)
    zeros = np.zeros(len(noise), int)
    return Rule(zeros, zeros, noise, np.ones_like(noise))


@jax.jit
def act(actors, obs, keys, step, rule):
    means, stds = jax.vmap(lambda actor: policy(actor, obs))(actors)
    rows = jnp.arange(len(obs))
    draw = lambda key: jax.random.normal(jax.random.fold_in(key, step), means.shape[2:])
    action, log_prob = squash(
        means[rule.mean, rows],
        rule.noise[:, None] * stds[rule.std, rows],
        jax.vmap(draw)(keys),
    )
    move = rule.move[:, None]
    return (1 - move) * jnp.tanh(means[0]) + move * action, log_prob


def stack_actors(actors):
    """Rollout policies run on the CPU, so critic work never delays the simulators."""
    actors = [actor.replace(opt_state=None, tx=None) for actor in actors]
    stacked = jax.tree.map(lambda *leaves: np.stack(leaves), *actors)
    return jax.device_put(stacked, jax.devices("cpu")[0])


def noise_keys(seeds, stream):
    with jax.default_device(jax.devices("cpu")[0]):
        return np.stack(
            [
                np.asarray(jax.random.fold_in(jax.random.PRNGKey(seed), stream))
                for seed in seeds
            ]
        )


def play(pool, actors, rule, keys, normalize, steps, slots):
    """Run the chosen slots together; arrays are indexed by decision, then slot."""
    slots = np.asarray(slots)
    active = np.zeros(len(pool.obs), bool)
    active[slots] = True
    commands = np.zeros((len(active), pool.action_dim), np.float32)
    ended = np.zeros(len(slots), bool)
    record = {k: [] for k in ("obs", "actions", "rewards", "log_probs", "alive")}
    for step in range(steps):
        obs = np.asarray(normalize(pool.obs[slots]), np.float32)
        action, log_prob = act(actors, obs, keys, step, rule)
        commands[slots] = action
        _, reward, terminated, truncated = pool.step(commands, active)
        values = obs, commands[slots], reward[slots], np.asarray(log_prob), ~ended
        for name, value in zip(record, values):
            record[name].append(value)
        ended = (terminated | truncated)[slots]
        if ended.all():
            break
    record = {name: np.stack(values) for name, values in record.items()}
    if not np.all(np.isfinite(record["rewards"])):
        raise ValueError("nonfinite rollout reward")
    return record


def discounted(values, alive, gamma):
    weights = gamma ** np.arange(len(values), dtype=np.float64)
    masked = np.where(alive, values, 0.0).astype(np.float64)
    return np.tensordot(weights, masked, axes=1)


def soft_return(rewards, log_probs, alive, alpha, gamma, reward_scale):
    """Reward and entropy parts, in the reward units the critics were trained on."""
    return (
        reward_scale * discounted(rewards, alive, gamma),
        -alpha * discounted(log_probs, alive, gamma),
    )


def noise_advantage(actor, critics, alpha, obs, noise, eps):
    """Each critic's soft advantage of `noise` over normal noise, with shared draws."""
    mean, std = policy(actor, obs)
    changed, changed_log_prob = squash(mean, noise * std, eps)
    normal, normal_log_prob = squash(mean, std, eps)
    states = jnp.broadcast_to(obs, (len(eps), *obs.shape)).reshape(-1, obs.shape[-1])

    def value(critic, actions):
        flat = actions.reshape(-1, actions.shape[-1])
        return critic_q(critic)(states, flat).reshape(len(eps), len(obs))

    gains, spreads = {}, {}
    for name, critic in critics.items():
        q = value(critic, normal)
        gains[name] = (value(critic, changed) - q).mean(0)
        spreads[name] = q.std(0)
    entropy = alpha * (normal_log_prob - changed_log_prob).mean(0)
    return gains, entropy, spreads


@partial(jax.jit, static_argnames="actions")
def _advantages(actor, critics, alpha, obs, key, noise, actions):
    def chunk(inputs):
        states, chunk_key = inputs
        shape = actions, len(states), actor.network_def.action_dim
        eps = jax.random.normal(chunk_key, shape)
        return noise_advantage(actor, critics, alpha, states, noise, eps)

    return jax.lax.map(chunk, (obs, jax.random.split(key, len(obs))))


def claim_noise(parent, obs, key, noise, actions):
    """Queue the critic work for visited states; the arrays are ready later."""
    flat = obs.reshape(-1, obs.shape[-1])
    padding = -len(flat) % CLAIM_CHUNK
    flat = np.concatenate([flat, np.zeros((padding, flat.shape[1]), np.float32)])
    return _advantages(
        parent.actor.replace(opt_state=None, tx=None),
        parent.critics,
        parent.alpha,
        flat.reshape(-1, CLAIM_CHUNK, flat.shape[1]),
        key,
        noise,
        actions,
    )


def clustered(values):
    """Mean and standard error with whole episodes as the independent units."""
    episodes = np.asarray(values).mean(1)
    return float(episodes.mean()), float(episodes.std(ddof=1) / np.sqrt(len(episodes)))


def _noise_batch(parent, pool, episodes, budget):
    """Per-start real and claimed gains for a batch of the parent's own episodes."""
    env, seed = parent.identity["environment"], parent.identity["seed"]
    seeds = [_seed("exp3-pilot3-a", env, seed, episode) for episode in episodes]
    width = 1 + len(NOISES)
    main = np.arange(len(seeds)) * width
    clones = (main[:, None] + 1 + np.arange(len(NOISES))).ravel()
    actors = stack_actors([parent.actor])
    pool.build(np.repeat(seeds, width))
    natural = play(
        pool,
        actors,
        one_actor(np.ones(len(seeds))),
        noise_keys(seeds, 0),
        parent.normalize,
        pool.episode_decisions,
        main,
    )
    lengths = natural["alive"].sum(0)
    pool.reset()
    position = np.zeros(len(seeds), int)
    commands = np.zeros((len(pool.obs), pool.action_dim), np.float32)
    rounds = []
    for index in range(budget.starts_per_episode):
        depth = index * lengths // budget.starts_per_episode
        for step in range(position.min(), depth.max()):
            moving = np.zeros(len(commands), bool)
            moving[main] = (position <= step) & (step < depth)
            commands[main] = natural["actions"][step]
            pool.step(commands, moving)
        position = depth
        pool.fork([(m, m + 1 + i) for m in main for i in range(len(NOISES))])
        run = play(
            pool,
            actors,
            one_actor(np.tile(NOISES, len(seeds))),
            np.repeat(noise_keys(seeds, index + 1), len(NOISES), axis=0),
            parent.normalize,
            budget.decisions,
            clones,
        )
        run = {
            k: v.reshape(len(v), len(seeds), len(NOISES), *v.shape[2:])
            for k, v in run.items()
        }
        claims = {}
        for column, noise in enumerate(NOISES):
            if noise != 1.0:
                key = _seed("exp3-pilot3-claim", env, seed, episodes[0], index, noise)
                claims[noise] = claim_noise(
                    parent,
                    run["obs"][:, :, column],
                    jax.random.PRNGKey(key),
                    noise,
                    budget.actions,
                )
        del run["obs"]
        rounds.append((run, claims))

    rows = []
    for run, claims in rounds:
        parts = soft_return(
            run["rewards"],
            run["log_probs"],
            run["alive"],
            parent.alpha,
            parent.gamma,
            parent.reward_scale,
        )
        row = {}
        for column, noise in enumerate(NOISES):
            if noise == 1.0:
                continue
            alive = run["alive"][:, :, column]
            unpack = lambda x: np.asarray(x).ravel()[: alive.size].reshape(alive.shape)
            gains, entropy, spreads = jax.tree.map(unpack, claims[noise])
            part = lambda x: discounted(x, alive, parent.gamma)
            reward, bonus = (p[:, column] - p[:, NOISES.index(1.0)] for p in parts)
            row[noise] = {
                "real": reward + bonus,
                "real_entropy_part": bonus,
                "claimed_entropy_part": part(entropy),
                **{name: part(gains[name] + entropy) for name in gains},
                **{f"spread_{k}": v.sum(0, where=alive) for k, v in spreads.items()},
                "states": alive.sum(0),
            }
        rows.append(row)
    # One array per quantity, shaped (episode, start).
    return {
        noise: {k: np.stack([r[noise][k] for r in rows], 1) for k in rows[0][noise]}
        for noise in rows[0]
    }


def test_a(parent, workers, budget=Budget(), approved_discounts=APPROVED_DISCOUNTS):
    """Real and claimed soft-return gain of changing the parent's action noise."""
    if parent.gamma not in approved_discounts:
        raise ValueError(
            f"critics were trained at discount {parent.gamma}, the plan approves "
            f"{approved_discounts}: the owner must decide which discount to use"
        )
    batches = []
    with SimPool(
        workers,
        env_args(parent.cfg),
        [0] * budget.batch_episodes * (1 + len(NOISES)),
        group=1 + len(NOISES),
        lifted=True,
    ) as pool:
        for attempt in (1, 2):  # an unclear real gain doubles the starts once
            first = (attempt - 1) * budget.episodes
            for start in range(first, first + budget.episodes, budget.batch_episodes):
                episodes = range(start, start + budget.batch_episodes)
                batches.append(_noise_batch(parent, pool, episodes, budget))
            data = {
                noise: {
                    k: np.concatenate([b[noise][k] for b in batches])
                    for k in batches[0][noise]
                }
                for noise in batches[0]
            }
            gain, error = clustered(data[0.5]["real"])
            if clear := abs(gain) >= 3 * error:
                break
    result = {
        "starts": int(data[0.5]["real"].size),
        "clear": bool(clear),
        "real_gain": {},
        "claimed_gain": {},
        "claimed_entropy_part": {},
        "spread": {
            name: float(data[0.5][f"spread_{name}"].sum() / data[0.5]["states"].sum())
            for name in parent.critics
        },
        "per_start": {},
    }
    for noise, values in data.items():
        gain, error = clustered(values["real"])
        label = str(noise)
        result["real_gain"][label] = {
            "gain": gain,
            "se": error,
            "entropy_part": float(values["real_entropy_part"].mean()),
        }
        result["claimed_gain"][label] = {
            name: float(values[name].mean()) for name in parent.critics
        }
        result["claimed_entropy_part"][label] = float(
            values["claimed_entropy_part"].mean()
        )
        result["per_start"][label] = {
            name: values[name].tolist() for name in ("real", *parent.critics)
        }
    return result
