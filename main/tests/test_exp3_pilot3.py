"""CPU checks for Experiment 3 Pilot 3 on a small saved Experiment 2 state."""

import dataclasses
import hashlib
import json
import pickle
import shutil
from unittest.mock import patch

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from omegaconf import OmegaConf
from tensorflow_probability.substrates import jax as tfp

from experiments import online_exp2
from experiments.exp12 import exp3_pilot3_critic as split
from experiments.exp12 import exp3_pilot3_load as load
from experiments.exp12 import exp3_pilot3_sim as sim
from experiments.exp12 import exp3_pilot3_tests as pilot
from experiments.exp12.exp3_pilot import EvaluationEnv
from experiments.exp12.state import latest_state_dir
from tests.exp12_helpers import patch_wandb

IDENTITY = {
    "environment": "humanoid-run",
    "seed": 3,
    "reference_regime": "reference_small",
}
TINY = {"small": (1, 8), "large": (1, 16)}
STEPS = 300


def write_parent(root):
    """A finished official state: real config, simulator and save code, tiny critics."""
    cfg = load.compose_official_config(IDENTITY)
    make = online_exp2.create_agent

    def tiny_shadow(observation_space, action_space, agent_cfg):
        wide = agent_cfg.critic_hidden_dim == 1536
        agent_cfg.critic_num_blocks, agent_cfg.critic_hidden_dim = TINY[
            "large" if wide else "small"
        ]
        return make(observation_space, action_space, agent_cfg)

    with (
        patch.object(online_exp2, "validate", return_value=(500000, [], [])),
        patch.object(online_exp2, "create_agent", tiny_shadow),
        patch(
            "experiments.exp12.online_exp2_diagnostic.reference_roles",
            return_value=(TINY["small"], None, None),
        ),
    ):
        runner = online_exp2.OnlineExp2(cfg, str(root))
    trainer = runner.trainer
    patchers = patch_wandb()
    try:
        trainer._attach_logger()
        obs, _ = trainer.train_env.reset()
        for step in range(STEPS):
            if step:  # as in training: the first action precedes the first statistic
                trainer.agent.obs_rms.update(obs)
            action = trainer.train_env.action_space.sample()
            following, reward, term, trunc, _ = trainer.train_env.step(action)
            trainer.buffer.add(
                dict(
                    observation=obs,
                    action=action,
                    reward=reward,
                    terminated=term,
                    truncated=trunc,
                    next_observation=following,
                )
            )
            obs = following
        trainer.interaction_step, trainer.raw_env_steps = STEPS, 1_000_000
        batch = trainer.buffer.sample_batch((2, 32))
        trainer.agent.update_many(
            0, batch, 30, **trainer.diagnostics.update_kwargs(trainer)
        )
        trainer.update_step = 2
        runner.shadows = {
            name: online_exp2.Shadow(s.critic, s.target, s.fresh_params, 2)
            for name, s in runner.shadows.items()
        }
        write_shadow = runner._save_shadow

        def official_extras(path):
            # OfficialExp2._save_shadow at 954b51e adds these to the common format.
            write_shadow(path)
            data = pickle.dumps({"shadow_log_bytes": 0})
            (path / "official_exp2.pkl").write_bytes(data)
            manifest = json.loads((path / "online_exp2_manifest.json").read_text())
            manifest.update(
                protocol="exp2-official-v1",
                official_sha256=hashlib.sha256(data).hexdigest(),
                wandb_ids={},
            )
            (path / "online_exp2_manifest.json").write_text(json.dumps(manifest))

        runner._save_shadow = official_extras
        runner.save()
        (root / "official_protocol.json").write_text(
            json.dumps({"protocol": "exp2-official-v1", "identity": IDENTITY})
        )
        (root / "analysis.json").write_text("{}")
    finally:
        for patcher in patchers:
            patcher.stop()
        trainer.close()
    return runner


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    root = tmp_path_factory.mktemp("exp2") / "humanoid-run_seed3_reference_small"
    with patch.object(load, "ARCHITECTURES", TINY):
        yield root, write_parent(root)


@pytest.fixture
def damaged(saved, tmp_path):
    root = tmp_path / saved[0].name
    shutil.copytree(saved[0], root)
    return root, latest_state_dir(root / "state"), saved[1].source_commit


def test_load_round_trip(saved):
    root, runner = saved
    parent = load.load_parent(root, runner.source_commit)
    equal = lambda a, b: jax.tree.map(np.testing.assert_array_equal, a, b)
    for name, shadow in runner.shadows.items():
        equal(parent.critics[name].params, shadow.critic.params)
    sac = runner.trainer._sac_agent
    equal(parent.actor.params, sac.actor.params)
    equal(parent.actor.opt_state, sac.actor.opt_state)
    assert parent.alpha == float(sac.temperature())
    raw = runner.trainer.buffer.get_observations()
    np.testing.assert_array_equal(parent.replay_observations, raw)
    np.testing.assert_array_equal(
        parent.normalize(raw), runner.trainer.agent._normalize(raw)
    )
    assert parent.identity == IDENTITY
    assert (parent.gamma, parent.reward_scale) == (0.99, 1.0)
    assert "buffer.npz" in parent.provenance["files_sha256"]


def test_load_rejects_bad_hash(damaged):
    root, state, commit = damaged
    payload = bytearray((state / "online_exp2.msgpack").read_bytes())
    payload[len(payload) // 2] ^= 1
    (state / "online_exp2.msgpack").write_bytes(payload)
    with pytest.raises(ValueError, match="online_exp2.msgpack"):
        load.load_parent(root, commit)


def test_load_rejects_missing_replay(damaged):
    root, state, commit = damaged
    (state / "buffer.npz").unlink()
    with pytest.raises(ValueError, match="buffer.npz"):
        load.load_parent(root, commit)


def edit_manifest(state, **values):
    path = state / "online_exp2_manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **values}))


def edit_pickle(path, **values):
    path.write_bytes(pickle.dumps({**pickle.loads(path.read_bytes()), **values}))


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda root, state: (root / "analysis.json").unlink(), "unfinished"),
        (
            lambda root, state: edit_pickle(state / "meta.pkl", raw_env_steps=950_000),
            "unfinished",
        ),
        (lambda root, state: edit_manifest(state, config_sha256="0"), "config"),
        (lambda root, state: edit_manifest(state, source_commit="0"), "commit"),
        (lambda root, state: edit_manifest(state, protocol="other"), "protocol"),
        (
            lambda root, state: edit_pickle(state / "obs_rms.pkl", count=17.0),
            "normalizer",
        ),
        (
            lambda root, state: edit_pickle(state / "meta.pkl", update_step=3),
            "counters",
        ),
    ],
)
def test_load_rejects_wrong_or_partial_state(damaged, damage, message):
    root, state, commit = damaged
    damage(root, state)
    with pytest.raises(ValueError, match=message):
        load.load_parent(root, commit)


def quadratic(slope, curvature):
    return lambda obs, a: (a @ slope) - 0.5 * ((a**2) @ curvature)


def test_mixing_a_critic_with_itself_returns_the_critic(saved):
    parent = load.load_parent(saved[0], saved[1].source_commit)
    q = split.critic_q(parent.critics["large"])
    obs = jnp.asarray(parent.normalize(parent.replay_observations[:32]), jnp.float32)
    mean, std = split.policy(parent.actor, obs)
    g = split.smoothed_slope(q, obs, mean, std, jax.random.PRNGKey(0))
    a = jnp.tanh(mean + std)
    np.testing.assert_allclose(
        split.mixed_q(q, q, obs, a, jnp.tanh(mean), g, g), q(obs, a), atol=1e-5
    )


def test_mix_takes_slope_from_line_and_curvature_from_brakes():
    line = quadratic(jnp.array([1.0, -2.0]), jnp.array([0.5, 0.5]))
    brakes = quadratic(jnp.array([3.0, 0.0]), jnp.array([4.0, 8.0]))
    obs = jnp.zeros((1, 3))
    mean, std = jnp.array([[0.2, -0.1]]), jnp.full((1, 2), 0.1)
    key = jax.random.PRNGKey(1)
    slopes = [split.smoothed_slope(q, obs, mean, std, key) for q in (line, brakes)]

    def mix(a):
        return split.mixed_q(line, brakes, obs, a[None], jnp.tanh(mean), *slopes)[0]

    smoothed = split.smoothed_slope(
        lambda o, a: split.mixed_q(line, brakes, o, a, jnp.tanh(mean), *slopes),
        obs,
        mean,
        std,
        key,
    )
    np.testing.assert_allclose(smoothed, slopes[0], atol=1e-5)
    curvature = jax.hessian(mix)(jnp.tanh(mean)[0])
    np.testing.assert_allclose(curvature, -np.diag([4.0, 8.0]), atol=1e-5)


def test_smoothed_slope_averages_over_the_actors_own_actions():
    # a kinked critic: slope 1 below zero, 0 above; a point derivative sees only one side
    kinked = lambda obs, a: jnp.minimum(a, 0.0).sum(-1)
    g = split.smoothed_slope(
        kinked, jnp.zeros((1, 3)), jnp.zeros((1, 1)), jnp.ones((1, 1)), jax.random.PRNGKey(0), 4096
    )
    np.testing.assert_allclose(g, 0.5, atol=0.03)


def test_squashed_action_matches_the_agents_distribution(saved):
    parent = load.load_parent(saved[0], saved[1].source_commit)
    obs = jnp.asarray(parent.normalize(parent.replay_observations[:8]), jnp.float32)
    for noise in (0.5, 1.0, 1.25):
        dist = parent.actor(observations=obs, temperature=noise)
        key = jax.random.PRNGKey(4)
        expected = dist.sample(seed=key)
        mean, std = split.policy(parent.actor, obs)
        eps = (dist.distribution.sample(seed=key) - mean) / (noise * std)
        action, log_prob = split.squash(mean, noise * std, eps)
        np.testing.assert_allclose(action, expected, atol=1e-5)
        np.testing.assert_allclose(log_prob, dist.log_prob(expected), rtol=1e-3)
        assert np.all(np.abs(action) <= 1)


ENVS = [("dmc", "humanoid-run"), ("dmc", "dog-run"), ("myosuite", "myo-pen-twirl")]


def env_kwargs(env_type, name):
    return dict(
        env_type=env_type,
        env_name=name,
        rescale_action=True,
        no_termination=False,
        action_repeat=2,
        reward_scale=1.0,
        max_episode_steps=1000 if env_type == "dmc" else 100,
    )


def drive(pool, actions):
    steps = [pool.obs.copy()]
    for action in actions:
        steps.append(np.concatenate([np.atleast_2d(x.T).T for x in pool.step(action)], 1))
    return steps


@pytest.mark.parametrize("env_type, name", ENVS)
def test_forked_simulator_continues_bit_for_bit(env_type, name):
    with sim.SimPool(1, env_kwargs(env_type, name), [5, 99], group=2) as pool:
        size = pool.action_dim
        rng = np.random.default_rng(0)
        for _ in range(4):
            pool.step(rng.uniform(-0.3, 0.3, (2, size)).astype(np.float32))
        pool.fork([(0, 1)])
        np.testing.assert_array_equal(pool.obs[0], pool.obs[1])
        for _ in range(12):
            action = rng.uniform(-0.3, 0.3, (1, size)).astype(np.float32)
            obs, reward, terminated, _ = pool.step(np.repeat(action, 2, 0))
            np.testing.assert_array_equal(obs[0], obs[1])
            assert reward[0] == reward[1] and terminated[0] == terminated[1]


@pytest.mark.parametrize("env_type, name", ENVS)
def test_pool_matches_the_single_environment_evaluator(env_type, name):
    """Same starts and transitions as exp3_pilot.EvaluationEnv, for any worker count."""
    kwargs = env_kwargs(env_type, name)
    cfg = OmegaConf.create({"env": kwargs})
    seeds, runs = [11, 12, 13], []
    actions = None
    for workers in (1, 2):
        with sim.SimPool(workers, kwargs, seeds) as pool:
            if actions is None:
                rng = np.random.default_rng(1)
                actions = rng.uniform(-1, 1, (6, 3, pool.action_dim)).astype(np.float32)
            runs.append(drive(pool, actions))
            pool.reset()
            runs.append(drive(pool, actions))
    for run in runs[1:]:
        for a, b in zip(runs[0], run):
            np.testing.assert_array_equal(a, b)
    env = EvaluationEnv(cfg, 0)
    try:
        for slot, seed in enumerate(seeds):
            obs, _ = env.reset(seed=seed)
            np.testing.assert_array_equal(obs[0], runs[0][0][slot])
            for t in range(len(actions)):
                obs, reward, term, trunc, _ = env.step(actions[t, slot : slot + 1])
                if term[0] or trunc[0]:
                    break
                np.testing.assert_array_equal(obs[0], runs[0][t + 1][slot, : obs.shape[1]])
                assert reward[0] == runs[0][t + 1][slot, obs.shape[1]]
    finally:
        env.close()


def test_time_limit_is_lifted_only_on_request():
    kwargs = env_kwargs("myosuite", "myo-key-turn")
    for lifted in (False, True):
        with sim.SimPool(1, kwargs, [1], lifted=lifted) as pool:
            assert pool.episode_decisions == 50
            ended = [
                pool.step(np.zeros((1, pool.action_dim), np.float32))[3][0] for _ in range(105)
            ]
        assert (ended.index(True) if any(ended) else None) == (None if lifted else 49)


def test_worker_errors_reach_the_caller():
    with sim.SimPool(1, env_kwargs("dmc", "humanoid-run"), [1]) as pool:
        with pytest.raises(RuntimeError, match="simulator worker failed"):
            pool.step(np.zeros((1, 3), np.float32))


# A two-state problem with known values. Noise is +1 or -1 with equal chance, so all
# 2**HORIZON noise sequences can be enumerated and no sampling error remains.
TOY_GAMMA, TOY_ALPHA, TOY_HORIZON = 0.3, 0.2, 12
ATOMS = jnp.array([[-1.0], [1.0]])


@struct.dataclass
class ToyActor:
    mean: jax.Array
    std: jax.Array

    def __call__(self, observations):
        mean, std = observations @ self.mean, observations @ self.std
        return tfp.distributions.TransformedDistribution(
            tfp.distributions.MultivariateNormalDiag(mean, std), tfp.bijectors.Tanh()
        )


def toy_reward(state, a):
    return jnp.where(state == 0, 1.0 - 2.0 * a**2, 0.5 * a - (a - 0.3) ** 2)


def toy_next(state, a):
    return jnp.where(state == 0, a > 0.45, a > -0.2).astype(int)


@struct.dataclass
class ToyCritic:
    """Exact soft action value of the 1x policy, for rewards multiplied by scale."""

    values: jax.Array
    scale: float

    def __call__(self, observations, actions):
        state, a = observations.argmax(-1), actions[:, 0]
        future = self.values[toy_next(state, a)]
        return (self.scale * toy_reward(state, a) + TOY_GAMMA * future)[:, None]


TOY = ToyActor(jnp.array([[0.3], [-0.1]]), jnp.array([[0.4], [0.5]]))


def toy_critic(scale):
    values = jnp.zeros(2)
    for _ in range(40):
        states = jnp.repeat(jnp.arange(2), 2)
        mean, std = split.policy(TOY, jnp.eye(2)[states])
        a, log_prob = split.squash(mean, std, jnp.tile(ATOMS, (2, 1)))
        q = ToyCritic(values, scale)(jnp.eye(2)[states], a)[:, 0]
        values = (q - TOY_ALPHA * log_prob).reshape(2, 2).mean(1)
    return ToyCritic(values, scale)


def toy_rollouts(noise):
    paths = 2**TOY_HORIZON
    bits = (np.arange(paths) >> np.arange(TOY_HORIZON)[:, None]) & 1
    state, states, rewards, log_probs = jnp.zeros(paths, int), [], [], []
    for row in bits:
        mean, std = split.policy(TOY, jnp.eye(2)[state])
        a, log_prob = split.squash(mean, noise * std, ATOMS[row])
        states.append(state)
        rewards.append(toy_reward(state, a[:, 0]))
        log_probs.append(log_prob)
        state = toy_next(state, a[:, 0])
    return map(np.array, (states, rewards, log_probs))


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_claimed_gain_equals_real_gain_for_an_exact_critic(scale):
    states, rewards, log_probs = toy_rollouts(0.5)
    _, base_rewards, base_log_probs = toy_rollouts(1.0)
    alive = np.ones(rewards.shape, bool)
    value = lambda r, lp, unit: sum(
        part.mean() for part in pilot.soft_return(r, lp, alive, TOY_ALPHA, TOY_GAMMA, unit)
    )

    def real(unit):
        return value(rewards, log_probs, unit) - value(base_rewards, base_log_probs, unit)

    assert len(np.unique(states)) == 2
    q, entropy, _ = pilot.noise_advantage(
        TOY,
        {"exact": toy_critic(scale)},
        TOY_ALPHA,
        jnp.eye(2)[states.ravel()],
        0.5,
        ATOMS[:, None],
    )
    advantage = (np.asarray(q["exact"]) + np.asarray(entropy)).reshape(states.shape)
    claimed = pilot.discounted(advantage, alive, TOY_GAMMA).mean()
    np.testing.assert_allclose(claimed, real(scale), atol=1e-4)
    # Ignoring the reward scale puts the two sides in different units.
    assert scale == 1 or abs(claimed - real(1.0)) > 1e-2


def test_discounting_stops_when_the_episode_ends():
    values = np.ones((4, 2))
    alive = np.array([[1, 1], [1, 1], [0, 1], [0, 1]], bool)
    np.testing.assert_allclose(pilot.discounted(values, alive, 0.5), [1.5, 1.875])


SMALL = pilot.Budget(
    episodes=4,
    starts_per_episode=2,
    decisions=6,
    actions=4,
    batch_episodes=2,
    updates=6,
    saves=(3, 6),
    main_update=3,
    batch_size=8,
    slope_samples=4,
    chunk=3,
    evaluation_episodes=2,
    policies_per_round=5,
    path_states=16,
)


@pytest.fixture(scope="module")
def parent(saved):
    return load.load_parent(saved[0], saved[1].source_commit)


def test_noise_test_is_reproducible_and_paired(parent):
    first, second = (pilot.test_a(parent, workers, SMALL) for workers in (1, 2))
    assert first == second
    assert first["starts"] in (8, 16)
    assert set(first["claimed_gain"]) == {"0.5", "1.25"}
    for noise in ("0.5", "1.25"):
        assert set(first["claimed_gain"][noise]) == {"small", "large"}
        assert np.isfinite(first["real_gain"][noise]["gain"])
        assert first["real_gain"][noise]["se"] > 0
    assert set(first["spread"]) == {"small", "large"}
    json.dumps(first, allow_nan=False)


def test_unclear_gain_doubles_the_starts_once(parent):
    huge_error = lambda values: (0.0, 1.0)
    with patch.object(pilot, "clustered", huge_error):
        result = pilot.test_a(parent, 1, SMALL)
    assert (result["starts"], result["clear"]) == (16, False)
    with patch.object(pilot, "clustered", lambda values: (10.0, 1.0)):
        result = pilot.test_a(parent, 1, SMALL)
    assert (result["starts"], result["clear"]) == (8, True)


def test_critic_trained_at_another_discount_needs_approval(parent):
    other = dataclasses.replace(parent, gamma=0.95)
    with pytest.raises(ValueError, match="discount"):
        pilot.test_a(other, 1, SMALL)
