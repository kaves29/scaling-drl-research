"""Exp3 Pilot 3: the price of noise (Test A) and the line/brakes swap (Test B)."""

import argparse
from dataclasses import asdict, dataclass
from functools import partial
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time
from typing import NamedTuple

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from experiments.exp12.exp3_pilot3_critic import (
    critic_q,
    mixed_q,
    policy,
    smoothed_slope,
    squash,
)
from experiments.exp12.exp3_pilot3_load import env_args, load_parent
from experiments.exp12.exp3_pilot3_sim import SimPool
from experiments.exp12.online_exp2_pilot import _seed
from experiments.exp12.precision import (
    configure_compilation_cache,
    set_matmul_precision,
)
from scale_rl.agents.sac.sac_update import update_actor
from utils.atomic_io import atomic_write_bytes, atomic_write_text

NOISES = (0.5, 1.0, 1.25)
# The critics' training discount (episode-length rule), approved by the owner.
DISCOUNTS = {
    "dog-run": 0.99,
    "humanoid-run": 0.99,
    "myo-key-turn": 0.95,
    "myo-pen-twirl": 0.95,
}
CLAIM_CHUNK = 128
# arm: (critic supplying the line, critic supplying the brakes); arm 0 is the parent.
ARMS = {
    1: ("small", "small"),
    2: ("large", "large"),
    3: ("large", "small"),
    4: ("small", "large"),
    5: ("large", "large"),  # with the temperature rescaled to the large critic's spread
}
PATH = (0.25, 0.5, 0.75)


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
    """Roll out a batch of the parent's own episodes and queue the critic work.

    The returned function waits for the critics and gives per-start real and claimed
    gains, so that the next batch can use the simulators in the meantime.
    """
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

    def finish():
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
                unpack = (
                    lambda x: np.asarray(x).ravel()[: alive.size].reshape(alive.shape)
                )
                gains, entropy, spreads = jax.tree.map(unpack, claims[noise])
                part = lambda x: discounted(x, alive, parent.gamma)
                reward, bonus = (p[:, column] - p[:, NOISES.index(1.0)] for p in parts)
                row[noise] = {
                    "real": reward + bonus,
                    "real_entropy_part": bonus,
                    "claimed_entropy_part": part(entropy),
                    **{name: part(gains[name] + entropy) for name in gains},
                    **{
                        f"spread_{k}": v.sum(0, where=alive) for k, v in spreads.items()
                    },
                    "states": alive.sum(0),
                }
            rows.append(row)
        # One array per quantity, shaped (episode, start).
        return {
            noise: {k: np.stack([r[noise][k] for r in rows], 1) for k in rows[0][noise]}
            for noise in rows[0]
        }

    return finish


def test_a(parent, workers, budget=Budget()):
    """Real and claimed soft-return gain of changing the parent's action noise."""
    expected = DISCOUNTS[parent.identity["environment"]]
    if parent.gamma != expected:
        raise ValueError(
            f"critics were trained at discount {parent.gamma}, "
            f"the plan says {expected}"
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
            queued = []
            for start in range(first, first + budget.episodes, budget.batch_episodes):
                episodes = range(start, start + budget.batch_episodes)
                queued.append(_noise_batch(parent, pool, episodes, budget))
            batches += [finish() for finish in queued]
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


def replay_batches(parent, budget, start=0, stop=None):
    """The same saved states and random keys for every arm."""
    seed = _seed(
        "exp3-pilot3-b", parent.identity["environment"], parent.identity["seed"]
    )
    rows = np.random.default_rng(seed).integers(
        0, len(parent.replay_observations), (budget.updates, budget.batch_size)
    )[start:stop]
    keys = jax.random.split(jax.random.PRNGKey(seed), budget.updates)[start:stop]
    obs = parent.normalize(parent.replay_observations[rows])
    return jnp.asarray(obs, jnp.float32), keys


@partial(jax.jit, static_argnames="slope_samples")
def _update_arms(actors, parent_actor, critics, alphas, obs, keys, slope_samples):
    q = {name: critic_q(critic) for name, critic in critics.items()}

    def body(actors, inputs):
        obs, key = inputs
        action_key, slope_key = jax.random.split(key)
        mean, std = policy(parent_actor, obs)
        slopes = {
            name: smoothed_slope(f, obs, mean, std, slope_key, slope_samples)
            for name, f in q.items()
        }

        def update(arm, line, brakes):
            def critic(observations, actions):
                if line == brakes:  # mixing a critic with itself changes nothing
                    return q[line](observations, actions)
                return mixed_q(
                    q[line],
                    q[brakes],
                    observations,
                    actions,
                    jnp.tanh(mean),
                    slopes[line],
                    slopes[brakes],
                )

            return update_actor(
                action_key,
                actors[arm],
                critic,
                lambda: alphas[arm],
                {"observation": obs},
                False,
            )[0]

        norms = {k: jnp.linalg.norm(g, axis=-1).mean() for k, g in slopes.items()}
        return {arm: update(arm, *parts) for arm, parts in ARMS.items()}, norms

    return jax.lax.scan(body, actors, (obs, keys))


def temperatures(parent, spread):
    alphas = {arm: parent.alpha for arm in ARMS}
    alphas[5] = parent.alpha * spread["large"] / spread["small"]
    return alphas


def train_arms(parent, spread, budget=Budget()):
    """Actors of every arm at each save point, and the critics' slope sizes.

    The updates are only queued: the actors of an early save point can be evaluated
    while the GPU still works on the later ones.
    """
    if any(step % budget.chunk for step in (*budget.saves, budget.updates)):
        raise ValueError("save points must be multiples of the compiled chunk")
    start = jax.tree.map(jnp.asarray, parent.actor)
    actors, saved, norms = dict.fromkeys(ARMS, start), {}, []
    for step in range(0, budget.updates + 1, budget.chunk):
        if step in budget.saves:
            saved[step] = {0: parent.actor, **actors}
        if step < budget.updates:
            obs, keys = replay_batches(parent, budget, step, step + budget.chunk)
            actors, norm = _update_arms(
                actors,
                start,
                parent.critics,
                temperatures(parent, spread),
                obs,
                keys,
                budget.slope_samples,
            )
            norms.append(norm)
    return saved, norms


def evaluate_policies(parent, actors, rules, seeds, workers, per_round, env_kwargs):
    """Whole-episode returns, in raw rewards, from the same starts and noise draws."""
    # Constant array shapes keep each policy's rounding, hence its return, unchanged
    # whatever else is evaluated beside it.
    actors = stack_actors(actors + [actors[0]] * (1 + len(ARMS) - len(actors)))
    names, returns = list(rules), {}
    with SimPool(workers, env_kwargs, list(seeds) * per_round) as pool:
        for first in range(0, len(names), per_round):
            group = names[first : first + per_round]
            padded = group + [group[0]] * (per_round - len(group))
            columns = np.repeat([rules[name] for name in padded], len(seeds), axis=0).T
            rule = Rule(
                columns[0].astype(int),
                columns[1].astype(int),
                columns[2].astype(np.float32),
                columns[3].astype(np.float32),
            )
            pool.reset()
            run = play(
                pool,
                actors,
                rule,
                np.tile(noise_keys(seeds, 0), (per_round, 1)),
                parent.normalize,
                pool.episode_decisions,
                np.arange(len(pool.obs)),
            )
            totals = run["rewards"].sum(0).reshape(per_round, len(seeds))
            returns.update((name, row.tolist()) for name, row in zip(group, totals))
    return returns


def evaluation_seeds(parent, budget):
    env, seed = parent.identity["environment"], parent.identity["seed"]
    count = budget.evaluation_episodes
    return [_seed("exp3-pilot3-eval", env, seed, i) for i in range(count)]


def path_claims(parent, actors, budget):
    """What each critic promises for moving the average action toward its own actor."""
    seed = _seed(
        "exp3-pilot3-path", parent.identity["environment"], parent.identity["seed"]
    )
    rows = np.random.default_rng(seed).integers(
        0, len(parent.replay_observations), budget.path_states
    )
    obs = parent.normalize(parent.replay_observations[rows])
    obs = jnp.asarray(obs, jnp.float32)
    start = jnp.tanh(policy(actors[0], obs)[0])
    claims = {}
    for arm in (1, 2):
        q = jax.jit(critic_q(parent.critics[ARMS[arm][0]]))
        end = jnp.tanh(policy(actors[arm], obs)[0])
        base = q(obs, start)
        claims[f"arm{arm}"] = {
            str(f): float((q(obs, (1 - f) * start + f * end) - base).mean())
            for f in (*PATH, 1.0)
        }
    return claims


def test_b(parent, spread, workers, budget=Budget()):
    """Train copies of the actor on frozen critic mixes, then compare real returns."""
    saved, norms = train_arms(parent, spread, budget)
    actors = saved[budget.main_update]
    rules = {}
    for arm in actors:
        rules[f"arm{arm}_noisy"] = arm, arm, 1.0, 1.0
        rules[f"arm{arm}_mean"] = arm, arm, 0.0, 1.0
    rules["mean1_noise2"] = 1, 2, 1.0, 1.0
    rules["mean2_noise1"] = 2, 1, 1.0, 1.0
    for arm in (1, 2):
        rules.update({f"path{arm}_{f}": (arm, arm, 0.0, f) for f in PATH})
    returns = evaluate_policies(
        parent,
        list(actors.values()),
        rules,
        evaluation_seeds(parent, budget),
        workers,
        budget.policies_per_round,
        env_args(parent.cfg),
    )
    if not all(np.all(np.isfinite(x)) for x in jax.tree.leaves(saved)):
        raise ValueError("nonfinite trained actor")
    result = {
        "returns": returns,
        "temperatures": {
            f"arm{arm}": float(a) for arm, a in temperatures(parent, spread).items()
        },
        "path_claims": path_claims(parent, actors, budget),
        "slope_norm": {
            k: float(np.mean([n[k] for n in norms])) for k in parent.critics
        },
    }
    return result, saved


def screen(parent, workers, budget=Budget()):
    """Untouched and random returns, measured before any Test A or B result."""
    seeds = evaluation_seeds(parent, budget)
    kwargs = env_args(parent.cfg)
    rules = {"parent_noisy": (0, 0, 1.0, 1.0), "parent_mean": (0, 0, 0.0, 1.0)}
    returns = evaluate_policies(
        parent, [parent.actor], rules, seeds, workers, budget.policies_per_round, kwargs
    )
    with SimPool(workers, kwargs, seeds) as pool:
        shape = pool.episode_decisions, pool.action_dim
        actions = [np.random.default_rng(s).uniform(-1, 1, shape) for s in seeds]
        rewards = [pool.step(a)[1] for a in np.stack(actions, 1).astype(np.float32)]
    returns["random"] = np.sum(rewards, 0).tolist()
    noisy, random = returns["parent_noisy"], returns["random"]
    error = np.sqrt((np.var(noisy, ddof=1) + np.var(random, ddof=1)) / len(seeds))
    return {
        "returns": returns,
        "saved_eval_returns": parent.saved_eval_returns,  # mean action, by the Exp2 run
        "usable": bool(np.mean(noisy) - np.mean(random) > 3 * error),
    }


def code_commit():
    """The running commit; results from edited code could not be reproduced."""
    git = partial(subprocess.check_output, cwd=Path(__file__).parent, text=True)
    if git(["git", "status", "--porcelain", "--untracked-files=no"]).strip():
        raise ValueError("commit the code before running: tracked files are modified")
    return git(["git", "rev-parse", "HEAD"]).strip()


def cpu_model():
    """Vendor, family and model number, such as AuthenticAMD-23-49."""
    try:
        first = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    except FileNotFoundError:
        return platform.machine()
    fields = dict(map(str.strip, x.split(":", 1)) for x in first.splitlines())
    return "-".join(fields.get(k, "?") for k in ("vendor_id", "cpu family", "model"))


def main(arguments=None, budget=Budget()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("screen", "a", "b"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="one Exp2 run")
    parser.add_argument("--exp2-commit", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args(arguments)
    out = args.results / args.run_dir.name
    source = {"pilot_commit": code_commit(), "exp2_commit": args.exp2_commit}

    def finished(stage):
        path = out / f"{stage}.json"
        if not path.is_file():
            return None
        record = json.loads(path.read_text())
        if record["source"] != source or record["budget"] != settings:
            raise ValueError(f"{path} was written by another commit or budget")
        return record

    settings = json.loads(json.dumps(asdict(budget)))
    if finished(args.stage):
        print(f"{out.name} {args.stage}: already finished", flush=True)
        return
    if args.stage != "screen":
        screened = finished("screen")
        if screened is None:
            raise ValueError("run the screen stage first")
        if not screened["result"]["usable"]:
            raise ValueError("no better than random: replace with the next seed")
    noise = finished("a") if args.stage == "b" else None
    if args.stage == "b" and noise is None:
        raise ValueError("Test B needs the spreads measured by Test A")
    # Another CPU rounds differently, the episodes drift apart and arm 0 misses its check.
    if args.stage == "b" and screened["runtime"]["cpu"] != cpu_model():
        raise ValueError(
            f"screened on {screened['runtime']['cpu']}, this is {cpu_model()}: "
            "Test B must run on the CPU model of the screen"
        )

    set_matmul_precision()
    configure_compilation_cache()
    began = time.monotonic()
    parent = load_parent(args.run_dir, args.exp2_commit)
    loaded = time.monotonic()
    if args.stage == "screen":
        result = screen(parent, args.workers, budget)
    elif args.stage == "a":
        result = test_a(parent, args.workers, budget)
    else:
        result, actors = test_b(parent, noise["result"]["spread"], args.workers, budget)
        params = {
            str(step): {str(arm): actor.params for arm, actor in arms.items()}
            for step, arms in actors.items()
        }
        atomic_write_bytes(out / "actors.msgpack", flax.serialization.to_bytes(params))
    own = resource.getrusage(resource.RUSAGE_SELF)
    simulators = resource.getrusage(resource.RUSAGE_CHILDREN)
    record = {
        "stage": args.stage,
        "identity": parent.identity,
        "source": source,
        "budget": settings,
        "discount": parent.gamma,
        "reward_scale": parent.reward_scale,
        "temperature": parent.alpha,
        "provenance": parent.provenance,
        "config": OmegaConf.to_container(parent.cfg, resolve=True),
        "runtime": {
            "device": jax.devices()[0].device_kind,
            "cpu": cpu_model(),
            "node": os.environ.get("NODE_NAME") or platform.node(),
            "jax": jax.__version__,
            "workers": args.workers,
            "load_seconds": loaded - began,
            "run_seconds": time.monotonic() - loaded,
            "cpu_seconds_main": own.ru_utime + own.ru_stime,
            "cpu_seconds_workers": simulators.ru_utime + simulators.ru_stime,
            "peak_mb_main": own.ru_maxrss // 1024,
            "peak_mb_worker": simulators.ru_maxrss // 1024,
        },
        "result": result,
    }
    text = json.dumps(record, indent=1, allow_nan=False)
    atomic_write_text(out / f"{args.stage}.json", text + "\n")
    print(f"{out.name} {args.stage}: {record['runtime']}", flush=True)


if __name__ == "__main__":
    main()
