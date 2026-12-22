"""Asymmetric SimBa-SAC on the core study's networks and update rule, for several seeds at once.

Nothing of the core algorithm is re-implemented: the networks are SACActor / SACClippedDoubleCritic
reading a slice of one observation vector, and every update is sac_agent._update_sac_networks_scan.
The compiled insert -> sample -> update -> act step follows the on-device replay pattern of PureJaxRL and
Flashbax (Apache-2.0); no code is copied.
"""

from typing import Any, NamedTuple, Tuple

import flax
import jax
import jax.numpy as jnp
import numpy as np

from application.config import as_dict
from application.state import EPISODE
from scale_rl.agents.sac.sac_agent import SACConfig, _init_sac_networks, _update_sac_networks_scan
from scale_rl.agents.sac.sac_network import SACActor, SACClippedDoubleCritic
from scale_rl.agents.sac.sac_update import update_actor, update_critic, update_target_network
from scale_rl.networks.trainer import Trainer

if not hasattr(np, "issctype"):
    # Isaac Lab needs NumPy 2, which dropped this public name; the core pins flax 0.8.4 and tfp 0.24.0 call it.
    from numpy._core.numerictypes import issctype

    np.issctype = issctype

ACTION_DIM = 2
DATA_STREAM = 0x41505044  # 'APPD'
BATCH, EXPLORE, EPISODES, NOISE, KL_REFERENCE, FIT, ACT, SCRAMBLE = range(1, 9)  # streams of the per-seed data key


class SlicedActor(SACActor):
    """SACActor that reads observations[..., view[0]:view[1]]."""

    view: Tuple[int, int] = (0, 0)

    def __call__(self, observations, temperature=1.0):
        return super().__call__(observations[..., slice(*self.view)], temperature)


class SlicedCritic(SACClippedDoubleCritic):
    """SACClippedDoubleCritic that reads observations[..., view[0]:view[1]]."""

    view: Tuple[int, int] = (0, 0)

    def __call__(self, observations, actions):
        return super().__call__(observations[..., slice(*self.view)], actions)


class Normalizer(NamedTuple):
    """Running mean and variance per input dimension (scale_rl RunningMeanStd as a JAX pytree)."""

    mean: jnp.ndarray
    var: jnp.ndarray
    count: jnp.ndarray

    @classmethod
    def create(cls, dim):
        return cls(jnp.zeros(dim), jnp.ones(dim), jnp.float32(1e-4))

    def update(self, x):
        n = x.shape[0]
        delta, total = x.mean(0) - self.mean, self.count + n
        m2 = self.var * self.count + x.var(0) * n + delta**2 * self.count * n / total
        return Normalizer(self.mean + delta * n / total, m2 / total, total)

    def __call__(self, x):
        return (x - self.mean) / jnp.sqrt(self.var + 1e-8)


@flax.struct.dataclass
class SeedState:
    """Everything one seed owns. Stacked over seeds on the leading axis."""

    rng: jnp.ndarray  # the core agent's stream
    data_key: jnp.ndarray  # batches, exploration, start conditions, sensor noise
    actor: Trainer
    critic: Trainer
    target_critic: Trainer
    temperature: Trainer
    normalizer: Normalizer
    replay: Any  # dict of [capacity, ...]
    churn_reference: jnp.ndarray
    kl_reference: jnp.ndarray


def sac_config(cfg, seed):
    agent = as_dict(cfg.agent)
    agent.pop("agent_type")
    agent.update(seed=seed, temp_target_entropy=float(cfg.agent.temp_target_entropy_coef) * ACTION_DIM)
    return SACConfig(**agent)


def init_networks(cfg, features, seed):
    """The core initialiser, once per input size, with the networks' definitions replaced by the sliced ones."""
    c = sac_config(cfg, seed)
    if not c.critic_use_cdq or c.mixed_precision:
        raise ValueError("the application study uses clipped double critics and FP32")
    actor_view, critic_view = features.inputs(cfg.info)
    width = lambda view: view[1] - view[0]
    rng, actor, *_ = _init_sac_networks(width(actor_view), ACTION_DIM, c)
    _, _, critic, target, temperature, *_ = _init_sac_networks(width(critic_view), ACTION_DIM, c)
    fields = lambda d: {k: getattr(d, k) for k in ("block_type", "num_blocks", "hidden_dim", "dtype")}
    actor = actor.replace(network_def=SlicedActor(**fields(actor.network_def), action_dim=ACTION_DIM, view=actor_view))
    sliced = SlicedCritic(**fields(critic.network_def), view=critic_view)
    return rng, actor, critic.replace(network_def=sliced), target.replace(network_def=sliced), temperature


class Learner:
    """Compiled functions over all seeds of one process. Host code only passes counters."""

    def __init__(self, cfg, features, maps, ranges):
        """ranges: number of (training layouts, goals, starts, base stations) that episodes are drawn from."""
        self.cfg, self.features, self.maps, self.ranges = cfg, features, maps, ranges
        self.sac = sac_config(cfg, int(cfg.seeds[0]))
        self.batch = int(cfg.buffer.sample_batch_size)
        self.rovers = int(cfg.num_train_envs)
        self.updates = int(cfg.updates_per_interaction_step) * self.rovers
        self.reference = int(cfg.diagnostics.kl_reference_size)
        # Counters are not mapped: under vmap a mapped counter would turn the core's lax.cond (per-sample actor
        # gradients every 30 updates) into a select that computes both sides every time.
        over_seeds = self.over_seeds
        self.step = over_seeds(self._step, (0, 0, 0, None, None, None), donate_argnums=1)
        self.collect = over_seeds(self._collect, (0, 0, 0, None, None), donate_argnums=1)
        self.start = over_seeds(self._start, (0, 0))
        self.churn_reference = over_seeds(self._churn_reference, (0, None, None))
        self.kl_reference = over_seeds(self._kl_reference, (0, None, None))
        self.next_action = over_seeds(self._next_action, (0, 0, None))
        self.act = over_seeds(self._act, (0, 0, None, None, None, None))
        self.act_scrambled = over_seeds(self._act_scrambled, (0, 0, None, None, None, None, None))
        self.fit_critic = over_seeds(self._fit_critic, (0, None, None, None), static_argnums=4)

    def over_seeds(self, f, axes, **options):
        """jit(vmap(f)). The maps (100 MB) go in as argument 0: as a closure XLA would compile them into every program,
        which makes compiling slow and gives every environment its own entries in the compile cache."""

        def call(maps, *args):
            kept, self.maps = self.maps, maps
            try:
                return jax.vmap(f, in_axes=axes)(*args)
            finally:
                self.maps = kept

        compiled = jax.jit(call, **options)
        return lambda *args: compiled(self.maps, *args)

    # ------------------------------------------------------------ state

    def init(self, capacity):
        states = [self._init_seed(int(seed), capacity) for seed in self.cfg.seeds]
        return stack(states)

    def _init_seed(self, seed, capacity):
        rng, actor, critic, target, temperature = init_networks(self.cfg, self.features, seed)
        dim, state = self.features.dim, self.features.state_dim
        return SeedState(
            rng=rng,
            data_key=jax.random.fold_in(jax.random.PRNGKey(seed), DATA_STREAM),
            actor=actor,
            critic=critic,
            target_critic=target,
            temperature=temperature,
            normalizer=Normalizer.create(dim),
            replay=empty_replay(capacity, state),
            churn_reference=jnp.zeros((self.batch, dim)),
            kl_reference=jnp.zeros((self.reference, dim)),
        )

    def draw(self, key, shape=()):
        """Start conditions of new episodes on training layouts; [*shape, 6] (state.EPISODE)."""
        u = jax.random.uniform(key, (*shape, len(EPISODE)))
        low, high = self.cfg.task.friction
        ids = jnp.floor(u[..., :4] * jnp.asarray(self.ranges))
        return jnp.concatenate([ids, (2 * u[..., 4:5] - 1) * jnp.pi, low + (high - low) * u[..., 5:6]], -1)

    def _start(self, s, _):
        key = jax.random.fold_in(jax.random.fold_in(s.data_key, EPISODES), 0)
        noise = jax.random.fold_in(jax.random.fold_in(s.data_key, NOISE), 0)
        return self.draw(key, (self.rovers,)), jax.random.normal(noise, (self.rovers,))

    # ------------------------------------------------------------ one control step

    def _step_inputs(self, s, count):
        """Next episodes and sensor noise for the control step that starts after `count` transitions."""
        key = lambda stream: jax.random.fold_in(jax.random.fold_in(s.data_key, stream), count + 1)
        return self.draw(key(EPISODES), (self.rovers,)), jax.random.normal(key(NOISE), (self.rovers, 2))

    def _insert(self, s, transition, count):
        capacity = s.replay["reward"].shape[0]
        at = count % capacity
        write = lambda old, new: jax.lax.dynamic_update_slice_in_dim(old, new.astype(old.dtype), at, 0)
        return s.replace(replay=jax.tree.map(write, s.replay, transition))

    def _collect(self, s, transition, state, count, first):
        """Before the replay can be sampled: store (unless it is the first call) and act uniformly at random."""
        stored = self._insert(s, transition, count - self.rovers)
        s = jax.tree.map(lambda a, b: jnp.where(first, a, b), s, stored)
        s = s.replace(normalizer=s.normalizer.update(self.features.observe(state, self.maps)))
        key = jax.random.fold_in(jax.random.fold_in(s.data_key, EXPLORE), count)
        action = jax.random.uniform(key, (self.rovers, ACTION_DIM), minval=-1.0, maxval=1.0)
        return s, action, *self._step_inputs(s, count)

    def _step(self, s, transition, state, count, first_update, size):
        """Store a transition, run 2 updates per transition, then choose the next actions.

        count: transitions per seed including this one; size: transitions that can be sampled."""
        s = self._insert(s, transition, count - self.rovers)
        s, info = self._update(s, count, first_update, size)
        return *self._next_action(s, state, count), info

    def _next_action(self, s, state, count):
        """Normaliser update and a policy sample, as the core agent's training-time sample_actions."""
        s = s.replace(normalizer=s.normalizer.update(self.features.observe(state, self.maps)))
        rng, key = jax.random.split(s.rng)
        action = s.actor(observations=self.normalized(s, state), temperature=1.0).sample(seed=key)
        return s.replace(rng=rng), action, *self._step_inputs(s, count)

    def normalized(self, s, state):
        return s.normalizer(self.features.observe(state, self.maps))

    def batches(self, s, key, shape, size):
        index = jax.random.randint(key, shape, 0, size)
        return self.as_batch(s, jax.tree.map(lambda x: x[index], s.replay))

    def as_batch(self, s, rows):
        """Core SAC batch from compact rows."""
        return {
            "observation": self.normalized(s, rows["state"]),
            "next_observation": self.normalized(s, rows["next"]),
            "action": rows["action"],
            "reward": rows["reward"],
            "terminated": rows["terminated"],
        }

    def _update(self, s, count, first_update, size):
        key = jax.random.fold_in(jax.random.fold_in(s.data_key, BATCH), count)
        c, d = self.sac, self.cfg.diagnostics
        rng, actor, critic, target, temperature, info = _update_sac_networks_scan(
            rng=s.rng,
            actor=s.actor,
            critic=s.critic,
            target_critic=s.target_critic,
            temperature=s.temperature,
            batches=self.batches(s, key, (self.updates, self.batch), size),
            first_update_step=first_update,
            gamma=c.gamma,
            n_step=c.n_step,
            critic_use_cdq=c.critic_use_cdq,
            target_tau=c.target_tau,
            temp_target_entropy=c.temp_target_entropy,
            churn_ref_batch={"observation": s.churn_reference},
            actor_grad_cosine_every=int(self.cfg.actor_grad_cosine_every),
            saturation_threshold=float(d.saturation_threshold) if d.enabled else None,
            kl_ref_observations=s.kl_reference if d.enabled else None,
        )
        return s.replace(rng=rng, actor=actor, critic=critic, target_critic=target, temperature=temperature), info

    # ------------------------------------------------------------ references, evaluation, critic fitting

    def _reference(self, s, stream, count, size, n):
        key = jax.random.fold_in(jax.random.fold_in(s.data_key, stream), count)
        return self.normalized(s, s.replay["state"][jax.random.randint(key, (n,), 0, size)])

    def _churn_reference(self, s, count, size):
        """Fixed for the whole run, like the core's first training batch."""
        return self._reference(s, BATCH, count, size, self.batch)

    def _kl_reference(self, s, count, size):
        """Redrawn at the start of every logging window (core diagnostic I1)."""
        return self._reference(s, KL_REFERENCE, count, size, self.reference)

    def _act(self, s, state, tag, t, temperature, noise_key):
        """Rollout policy outside training: (action, sensor noise). Never changes the training state.

        temperature 0 is the deterministic policy. (tag, t) names the action draw; the sensor noise depends
        on noise_key only, so all seeds and conditions are evaluated under the same noise."""
        key = s.data_key
        for part in (ACT, tag, t):
            key = jax.random.fold_in(key, part)
        action = s.actor(observations=self.normalized(s, state), temperature=temperature).sample(seed=key)
        return action, jax.random.normal(jax.random.fold_in(noise_key, t), (state.shape[0], 2))

    def _act_scrambled(self, s, state, tag, t, temperature, noise_key, size):
        """_act with every rover's RSSI history replaced by the history of a random replay state."""
        key = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(s.data_key, SCRAMBLE), tag), t)
        donor = s.replay["state"][jax.random.randint(key, (state.shape[0],), 0, size)]
        for name in ("rssi", "count"):
            cols = self.features.slices[name]
            state = state.at[:, cols].set(donor[:, cols])
        return self._act(s, state, tag, t, temperature, noise_key)

    def _fit_critic(self, s, first, size, steps):
        """Pilot 3: `steps` critic updates on the saved replay with the actor and temperature frozen."""
        c = self.sac

        def body(carry, step):
            critic, target = carry
            key = jax.random.fold_in(jax.random.fold_in(s.data_key, FIT), step)
            batch_key, critic_key = jax.random.split(key)
            batch = self.batches(s, batch_key, (self.batch,), size)
            critic, info = update_critic(
                critic_key, s.actor, critic, target, s.temperature, batch, c.gamma, c.n_step, c.critic_use_cdq
            )
            target, _ = update_target_network(critic, target, c.target_tau)
            return (critic, target), info

        (critic, target), info = jax.lax.scan(body, (s.critic, s.target_critic), first + jnp.arange(steps))
        return critic, target, info


def actor_gradient(s, batch, critic_use_cdq=True):
    """Norms of one actor gradient and of the parameter step it would cause; nothing is kept."""
    actor, info = update_actor(jax.random.PRNGKey(0), s.actor, s.critic, s.temperature, batch, critic_use_cdq)
    step = jax.tree.map(lambda a, b: a - b, actor.params, s.actor.params)
    return info["train/actor_gnorm"], jnp.sqrt(sum((x**2).sum() for x in jax.tree.leaves(step)))


def empty_replay(capacity, state_dim):
    return {
        "state": jnp.zeros((capacity, state_dim)),
        "next": jnp.zeros((capacity, state_dim)),
        "action": jnp.zeros((capacity, ACTION_DIM)),
        "reward": jnp.zeros(capacity),
        "terminated": jnp.zeros(capacity),
        "truncated": jnp.zeros(capacity),
    }


def stack(trees):
    """Stacks pytrees leaf by leaf; static fields (network definition, optimiser) come from the first."""
    leaves = [jax.tree_util.tree_leaves(t) for t in trees]
    return jax.tree_util.tree_unflatten(jax.tree_util.tree_structure(trees[0]), [jnp.stack(x) for x in zip(*leaves)])


def take(tree, i):
    return jax.tree.map(lambda x: x[i], tree)
