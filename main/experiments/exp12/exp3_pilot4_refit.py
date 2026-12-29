"""Exp3 Pilot 4, stages B and C: fresh critics of other shapes on the saved replay."""

from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.exp12.exp3_pilot3_critic import policy
from experiments.exp12.exp3_pilot3_tests import Budget, replay_batches
from experiments.exp12.exp3_pilot4_swap import (
    STATES,
    evaluate_actors,
    measure,
)
from experiments.exp12.online_exp2 import Shadow, _paired_shadow_update
from experiments.exp12.online_exp2_pilot import _seed
from scale_rl.agents.sac.sac_network import SACCritic
from scale_rl.agents.sac.sac_update import update_actor
from scale_rl.networks.critics import LinearCritic
from scale_rl.networks.layers import ResidualBlock
from scale_rl.networks.trainer import Trainer
from scale_rl.networks.utils import orthogonal_init

UPDATES = 66_001
CHUNK = 1000
# name: (blocks, width, extra action path, starting-weight stream)
STAGE_B = {
    "S": (2, 512, None, 1),
    "S2": (2, 512, None, 3),
    "L": (4, 1536, None, 2),
    "L2": (4, 1536, None, 4),
    "D": (4, 512, None, 5),  # depth only
    "W": (2, 1536, None, 6),  # width only
}
STAGE_C = {
    "L_gate": (4, 1536, "gate", 2),
    "L_add": (4, 1536, "add", 2),
    "S_gate": (2, 512, "gate", 1),
}


class ActionPathCritic(nn.Module):
    """SimBa critic that adds the action again before every block.

    "gate" scales the added signal by the normalised features, so the state decides
    how strongly the action acts. "add" is its control without that.
    """

    num_blocks: int
    hidden_dim: int
    mode: str

    @nn.compact
    def __call__(self, observations, actions):
        x = jnp.concatenate((observations, actions), axis=1)
        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal_init(1))(x)
        for index in range(self.num_blocks):
            path = nn.Dense(
                self.hidden_dim,
                use_bias=False,
                kernel_init=orthogonal_init(1),
                name=f"action_{index}",
            )(actions)
            if self.mode == "gate":
                path = path * nn.LayerNorm(name=f"gate_{index}")(x)
            x = ResidualBlock(
                self.hidden_dim, dtype=jnp.float32, name=f"ResidualBlock_{index}"
            )(x + path)
        x = nn.LayerNorm(name="final_norm")(x)
        return LinearCritic(name="predictor")(x)


def make_critic(cfg, spec, seed, obs_dim, action_dim):
    """A fresh critic and its target, with the settings of the Exp2 shadows."""
    blocks, width, mode, stream = spec
    if mode is None:
        network = SACCritic(cfg.agent.critic_block_type, blocks, width, jnp.float32)
    else:
        network = ActionPathCritic(blocks, width, mode)
    key = jax.random.PRNGKey(_seed("exp3-pilot4-init", seed, stream))
    inputs = {
        "rngs": key,
        "observations": jnp.zeros((1, obs_dim)),
        "actions": jnp.zeros((1, action_dim)),
    }
    critic = Trainer.create(
        network_def=network,
        network_inputs=inputs,
        tx=optax.adamw(
            learning_rate=cfg.agent.critic_learning_rate,
            weight_decay=cfg.agent.critic_weight_decay,
        ),
    )
    return critic, Trainer.create(network_def=network, network_inputs=inputs, tx=None)


@partial(jax.jit, static_argnames=("gamma", "n_step", "target_tau"))
def _refit_chunk(
    critics, actor, alpha, data, rows, keys, gamma, n_step, target_tau
):
    def body(critics, inputs):
        rows, key = inputs
        batch = {name: values[rows] for name, values in data.items()}
        shadows = {name: Shadow(*pair, None, 0) for name, pair in critics.items()}
        updated, _ = _paired_shadow_update(
            actor,
            lambda: alpha,
            shadows,
            batch,
            key,
            gamma,
            n_step,
            target_tau,
            False,
        )
        return {k: (v.critic, v.target) for k, v in updated.items()}, None

    return jax.lax.scan(body, critics, (rows, keys))[0]


def replay_data(parent):
    replay, normalize = parent.replay, parent.normalize
    data = {
        "observation": normalize(parent.replay_observations),
        "action": replay["actions"],
        "reward": replay["rewards"],
        "terminated": replay["terminateds"],
        "next_observation": normalize(replay["next_observations"]),
    }
    return {name: jnp.asarray(value, jnp.float32) for name, value in data.items()}


def refit(parent, shapes, updates=UPDATES, batch_size=256, chunk=CHUNK):
    """Train every critic from zero on the same minibatches in the same order."""
    if int(parent.cfg.n_step) != 1:  # the saved replay holds single steps
        raise ValueError("refitting supports only the 1-step Exp2 setting")
    env, seed = parent.identity["environment"], parent.identity["seed"]
    obs_dim = parent.replay_observations.shape[1]
    action_dim = parent.replay["actions"].shape[1]
    critics = {
        name: make_critic(parent.cfg, spec, seed, obs_dim, action_dim)
        for name, spec in shapes.items()
    }
    data = replay_data(parent)
    stream = _seed("exp3-pilot4-refit", env, seed)
    rng = np.random.default_rng(stream)
    actor = parent.actor.replace(opt_state=None, tx=None)
    for first in range(0, updates, chunk):
        count = min(chunk, updates - first)
        rows = rng.integers(0, len(parent.replay_observations), (count, batch_size))
        keys = jax.random.split(
            jax.random.fold_in(jax.random.PRNGKey(stream), first), count
        )
        critics = _refit_chunk(
            critics,
            actor,
            parent.alpha,
            data,
            jnp.asarray(rows),
            keys,
            parent.gamma,
            1,
            float(parent.cfg.agent.target_tau),
        )
    trained = {name: pair[0] for name, pair in critics.items()}
    targets = {name: pair[1] for name, pair in critics.items()}
    if not all(np.all(np.isfinite(x)) for x in jax.tree.leaves(trained)):
        raise ValueError("nonfinite refit critic")
    return trained, targets


@jax.jit
def _td_error(actor, critic, target, alpha, batch, key, gamma):
    next_dist = actor(observations=batch["next_observation"])
    actions = next_dist.sample(seed=key)
    next_q = target(observations=batch["next_observation"], actions=actions)
    soft = next_q.reshape(-1) - alpha * next_dist.log_prob(actions)
    goal = batch["reward"] + gamma * (1 - batch["terminated"]) * soft
    predicted = critic(observations=batch["observation"], actions=batch["action"])
    return jnp.mean((predicted.reshape(-1) - goal) ** 2)


def heldout_td(parent, critics, targets, heldout):
    """Squared TD error of each critic on the run's last held-out trajectory."""
    batch = {
        "observation": parent.normalize(heldout["observation"]),
        "action": heldout["action"],
        "reward": heldout["reward"],
        "terminated": heldout["terminated"],
        "next_observation": parent.normalize(heldout["next_observation"]),
    }
    batch = {name: jnp.asarray(value, jnp.float32) for name, value in batch.items()}
    batch["reward"], batch["terminated"] = (
        batch[k].reshape(-1) for k in ("reward", "terminated")
    )
    actor = parent.actor.replace(opt_state=None, tx=None)
    key = jax.random.PRNGKey(0)
    return {
        name: float(
            _td_error(
                actor,
                critics[name],
                targets[name],
                parent.alpha,
                batch,
                key,
                parent.gamma,
            )
        )
        for name in critics
    }


@jax.jit
def _update_actors(actors, critics, alpha, obs, keys):
    def body(actors, inputs):
        obs, key = inputs
        action_key, _ = jax.random.split(key)
        return {
            name: update_actor(
                action_key,
                actors[name],
                critic,
                lambda: alpha,
                {"observation": obs},
                False,
            )[0]
            for name, critic in critics.items()
        }, None

    return jax.lax.scan(body, actors, (obs, keys))[0]


def train_copies(parent, critics, budget=Budget()):
    """One actor copy per frozen critic, on the batches and keys of Pilot 3."""
    start = jax.tree.map(jnp.asarray, parent.actor)
    actors = dict.fromkeys(critics, start)
    frozen = {k: v.replace(opt_state=None, tx=None) for k, v in critics.items()}
    for step in range(0, budget.main_update, budget.chunk):
        obs, keys = replay_batches(parent, budget, step, step + budget.chunk)
        actors = _update_actors(actors, frozen, parent.alpha, obs, keys)
    return actors


def stage_refit(
    parent,
    shapes,
    heldout,
    workers,
    budget=Budget(),
    updates=UPDATES,
    states=STATES,
):
    """Stage B or C: refit, measure the advice and held-out fit, then actor returns."""
    critics, targets = refit(parent, shapes, updates, budget.batch_size)
    frozen = {k: v.replace(opt_state=None, tx=None) for k, v in critics.items()}
    _, measured = measure(parent, frozen, budget, states)
    actors = train_copies(parent, critics, budget)
    result = {
        **measured,
        "updates": updates,
        "heldout_td": heldout_td(parent, frozen, targets, heldout),
        "returns": evaluate_actors(parent, actors, workers, budget),
    }
    return result, {name: critic.params for name, critic in critics.items()}
