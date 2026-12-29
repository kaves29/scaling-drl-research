"""Exp3 Pilot 4, stage A: how generic each critic's advice is, and part-swaps."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from experiments.exp12.exp3_pilot3_critic import (
    critic_q,
    mixed_q,
    policy,
    smoothed_slope,
)
from experiments.exp12.exp3_pilot3_load import env_args
from experiments.exp12.exp3_pilot3_tests import (
    Budget,
    evaluate_policies,
    evaluation_seeds,
    replay_batches,
)
from experiments.exp12.online_exp2_pilot import _seed
from scale_rl.agents.sac.sac_update import update_actor

STATES = 2048
# arm: (state-specific advice, generic advice, brakes); arm 0 is the parent.
ARMS = {
    1: ("small", "small", "small"),
    2: ("large", "large", "large"),
    3: ("large", "large", "small"),
    4: ("small", "small", "large"),
    5: ("small", "large", "small"),
    6: ("large", "small", "small"),
    7: ("small", "large", "large"),
    8: ("large", "small", "large"),
    9: ("large", None, "large"),
    10: "half",  # small's advice, rescaled so half its energy is generic
    11: "full",  # small's average advice in every state, at the full slope size
    12: ("reference", "reference", "reference"),
}
# Arms one evaluation call holds beside the parent: Pilot 3 stacks six actors, and
# the same array shapes keep the same rounding.
GROUP = 5


def fixed_states(parent, count):
    seed = _seed(
        "exp3-pilot4-states", parent.identity["environment"], parent.identity["seed"]
    )
    rows = np.random.default_rng(seed).integers(
        0, len(parent.replay_observations), count
    )
    return jnp.asarray(parent.normalize(parent.replay_observations[rows]), jnp.float32)


@partial(jax.jit, static_argnames="samples")
def slopes_at_parent(actor, critic, obs, key, samples):
    mean, std = policy(actor, obs)
    return smoothed_slope(critic_q(critic), obs, mean, std, key, samples)


def generic_share(g):
    """Share of the slope energy that is the same in every state.

    The squared mean of n noisy slopes overstates the squared true mean, so the
    squared length of the average is taken from distinct pairs of states only.
    """
    g = np.asarray(g, np.float64)
    n, mean = len(g), g.mean(0)
    energy = (g**2).sum(1).mean()
    return float((n * (mean**2).sum() - energy) / (n - 1) / energy)


def describe(g):
    g = np.asarray(g, np.float64)
    n = len(g)
    unit = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)
    total = unit.sum(0)
    return {
        "generic_share": generic_share(g),
        "mean_pairwise_cosine": float((total @ total - n) / (n * (n - 1))),
        "slope_norm": float(np.linalg.norm(g, axis=1).mean()),
    }


def measure(parent, critics, budget=Budget(), states=STATES):
    """Slopes of each critic at the parent's average action, on fixed states."""
    obs = fixed_states(parent, states)
    actor = parent.actor.replace(opt_state=None, tx=None)
    key = jax.random.PRNGKey(
        _seed(
            "exp3-pilot4-slope",
            parent.identity["environment"],
            parent.identity["seed"],
        )
    )
    slopes = {
        name: np.asarray(
            slopes_at_parent(actor, critic, obs, key, budget.slope_samples)
        )
        for name, critic in critics.items()
    }
    action = np.tanh(np.asarray(policy(actor, obs)[0]))
    return slopes, {
        "critics": {name: describe(g) for name, g in slopes.items()},
        "saturation": float((np.abs(action) > 0.99).mean()),
    }


def constants(slopes):
    """Fixed numbers every arm needs, taken from the measured slopes."""
    averages = {name: g.mean(0) for name, g in slopes.items()}
    small = np.asarray(slopes["small"], np.float64)
    mean = small.mean(0)
    energy = (small**2).sum(1).mean()
    shared, specific = (mean**2).sum(), ((small - mean) ** 2).sum(1).mean()
    if not min(shared, specific) > 0:
        raise ValueError("the small critic's advice has no generic or specific part")
    half = (np.sqrt(energy / 2 / specific), np.sqrt(energy / 2 / shared))
    return averages, {"half": half, "full": (0.0, np.sqrt(energy / shared))}


def line_slope(arm, own, averages, scales):
    """The slope an arm's actor follows at the parent's action."""
    parts = ARMS[arm]
    if isinstance(parts, str):  # planted harm, built from the small critic
        specific, generic = scales[parts]
        mean = averages["small"]
        return specific * (own["small"] - mean) + generic * mean
    specific, generic, _ = parts
    g = own[specific] - averages[specific]
    return g if generic is None else g + averages[generic]


def _plain(arm):
    """Arms that are one whole critic keep that critic unchanged, as Pilot 3 does."""
    parts = ARMS[arm]
    if isinstance(parts, str) or len(set(parts)) != 1:
        return None
    return parts[0]


@partial(jax.jit, static_argnames="slope_samples")
def _update_swaps(
    actors, parent_actor, critics, alpha, averages, scales, obs, keys, slope_samples
):
    q = {name: critic_q(critic) for name, critic in critics.items()}

    def body(actors, inputs):
        obs, key = inputs
        action_key, slope_key = jax.random.split(key)
        mean, std = policy(parent_actor, obs)
        own = {
            name: smoothed_slope(f, obs, mean, std, slope_key, slope_samples)
            for name, f in q.items()
        }

        def update(arm):
            def critic(observations, actions):
                if name := _plain(arm):
                    return q[name](observations, actions)
                parts = ARMS[arm]
                specific, generic, brakes = (
                    ("small",) * 3 if isinstance(parts, str) else parts
                )
                # An unchanged advice is used as it is, as in Pilot 3's arms.
                g = (
                    own[specific]
                    if specific == generic and not isinstance(parts, str)
                    else line_slope(arm, own, averages, scales)
                )
                return mixed_q(
                    q[specific],
                    q[brakes],
                    observations,
                    actions,
                    jnp.tanh(mean),
                    g,
                    own[brakes],
                )

            return update_actor(
                action_key,
                actors[arm],
                critic,
                lambda: alpha,
                {"observation": obs},
                False,
            )[0]

        return {arm: update(arm) for arm in ARMS}, None

    return jax.lax.scan(body, actors, (obs, keys))[0]


def train_swaps(parent, critics, slopes, budget=Budget()):
    """One actor copy per arm, all on the same batches and keys as Pilot 3."""
    if budget.main_update % budget.chunk:
        raise ValueError("main_update must be a multiple of the compiled chunk")
    averages, scales = constants(slopes)
    start = jax.tree.map(jnp.asarray, parent.actor)
    actors = dict.fromkeys(ARMS, start)
    for step in range(0, budget.main_update, budget.chunk):
        obs, keys = replay_batches(parent, budget, step, step + budget.chunk)
        actors = _update_swaps(
            actors,
            start,
            critics,
            parent.alpha,
            averages,
            scales,
            obs,
            keys,
            budget.slope_samples,
        )
    return actors


def evaluate_actors(parent, actors, workers, budget=Budget()):
    """Returns of each named actor, with the untouched parent as "0" beside them."""
    if not all(np.all(np.isfinite(x)) for x in jax.tree.leaves(actors)):
        raise ValueError("nonfinite trained actor")
    names, result = list(actors), {}
    for first in range(0, len(names), GROUP):
        group = names[first : first + GROUP]
        stacked = [parent.actor, *(actors[name] for name in group)]
        rules = {}
        for index, name in enumerate(["0", *map(str, group)]):
            rules[f"{name} noisy"] = index, index, 1.0, 1.0
            rules[f"{name} mean"] = index, index, 0.0, 1.0
        returns = evaluate_policies(
            parent,
            stacked,
            rules,
            evaluation_seeds(parent, budget),
            workers,
            budget.policies_per_round,
            env_args(parent.cfg),
        )
        for rule, values in returns.items():
            name, kind = rule.split()
            result.setdefault(name, {})[kind] = values
    return result


def stage_a(parent, workers, budget=Budget(), states=STATES):
    critics = {**parent.critics, "reference": parent.reference_critic}
    critics = {
        name: critic.replace(opt_state=None, tx=None)
        for name, critic in critics.items()
    }
    slopes, measured = measure(parent, critics, budget, states)
    averages, scales = constants(slopes)
    # The measure must see the planted harm: small < arm 10 < arm 11.
    planted = {
        str(arm): generic_share(line_slope(arm, slopes, averages, scales))
        for arm in (10, 11)
    }
    actors = train_swaps(parent, critics, slopes, budget)
    return {
        **measured,
        "planted_share": planted,
        "returns": evaluate_actors(parent, actors, workers, budget),
    }
