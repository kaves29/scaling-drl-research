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
from experiments.exp12 import exp3_pilot3_gates as gates
from experiments.exp12 import exp3_pilot3_load as load
from experiments.exp12 import exp3_pilot3_sim as sim
from experiments.exp12 import exp3_pilot3_tests as pilot
from experiments.exp12.envs import _make_one_env
from experiments.exp12.exp3_pilot import EvaluationEnv
from experiments.exp12.state import latest_state_dir
from scale_rl.agents.sac.sac_update import update_actor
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


def test_state_saved_on_a_gpu_loads_without_one(damaged):
    root, state, commit = damaged
    file = state / "agent_ckpt" / "_sharding"
    text = file.read_text()
    name = str(jax.devices()[0])
    assert name in text
    file.write_text(text.replace(name, "cuda:0"))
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
        kinked,
        jnp.zeros((1, 3)),
        jnp.zeros((1, 1)),
        jnp.ones((1, 1)),
        jax.random.PRNGKey(0),
        4096,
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
        steps.append(
            np.concatenate([np.atleast_2d(x.T).T for x in pool.step(action)], 1)
        )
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
                np.testing.assert_array_equal(
                    obs[0], runs[0][t + 1][slot, : obs.shape[1]]
                )
                assert reward[0] == runs[0][t + 1][slot, obs.shape[1]]
    finally:
        env.close()


def test_time_limit_is_lifted_only_on_request():
    kwargs = env_kwargs("myosuite", "myo-key-turn")
    for lifted in (False, True):
        with sim.SimPool(1, kwargs, [1], lifted=lifted) as pool:
            assert pool.episode_decisions == 50
            ended = [
                pool.step(np.zeros((1, pool.action_dim), np.float32))[3][0]
                for _ in range(105)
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
        part.mean()
        for part in pilot.soft_return(r, lp, alive, TOY_ALPHA, TOY_GAMMA, unit)
    )

    def real(unit):
        return value(rewards, log_probs, unit) - value(
            base_rewards, base_log_probs, unit
        )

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


def test_noise_test_matches_a_plain_loop(parent):
    """Forked, batched rollouts equal one simulator replayed from the start each time."""

    def first_feature(actor, critics, alpha, obs, key, noise, actions):
        blank = np.zeros(obs.shape[:2])
        return {k: obs[..., 0] for k in critics}, blank, {k: blank for k in critics}

    natural, play = [], pilot.play

    def recording_play(*args):
        record = play(*args)
        if len(record["actions"]) > SMALL.decisions:  # the parent's own episodes
            natural.extend(record["actions"].swapaxes(0, 1))
        return record

    with (
        patch.object(pilot, "_advantages", first_feature),
        patch.object(pilot, "play", recording_play),
    ):
        fast = pilot.test_a(parent, 1, SMALL)
    kwargs = load.env_args(parent.cfg)
    kwargs.pop("seed")

    def roll(env, obs, key, noise, steps):
        actions, rewards, log_probs, features = [], [], [], []
        for step in range(steps):
            z = jnp.asarray(parent.normalize(obs[None]), jnp.float32)
            mean, std = split.policy(parent.actor, z)
            eps = jax.random.normal(jax.random.fold_in(key, step), mean.shape[1:])
            a, log_prob = split.squash(mean, noise * std, eps[None])
            obs, reward, _, truncated, _ = env.step(np.asarray(a[0]))
            actions.append(np.asarray(a[0]))
            rewards.append(reward)
            log_probs.append(float(log_prob[0]))
            features.append(float(z[0, 0]))
            if truncated:
                break
        weights = 0.99 ** np.arange(len(rewards))
        soft = np.dot(weights, np.array(rewards) - parent.alpha * np.array(log_probs))
        return actions, soft, np.dot(weights, features)

    for episode in (0, 3):  # one from each batch
        seed = pilot._seed("exp3-pilot3-a", "humanoid-run", IDENTITY["seed"], episode)
        env = _make_one_env(**kwargs, seed=seed)
        key = jax.random.fold_in(jax.random.PRNGKey(seed), 0)
        # Rounding differs with the batch size and grows chaotically, so the plain
        # policy is compared early and the recorded actions lead to the later start.
        own = roll(env, env.reset()[0], key, 1.0, 5)[0]
        np.testing.assert_allclose(own, natural[episode][:5], atol=1e-4)
        assert len(natural[episode]) == 500
        for index, depth in enumerate((0, 250)):
            key = jax.random.fold_in(jax.random.PRNGKey(seed), index + 1)
            soft, claim = {}, {}
            for noise in (0.5, 1.0, 1.25):
                env = _make_one_env(**kwargs, seed=seed)
                obs, _ = env.reset()
                for a in natural[episode][:depth]:
                    obs, *_ = env.step(a)
                _, soft[noise], claim[noise] = roll(
                    env, obs, key, noise, SMALL.decisions
                )
            for noise in (0.5, 1.25):
                values = {
                    k: v[episode][index]
                    for k, v in fast["per_start"][str(noise)].items()
                }
                assert values["real"] == pytest.approx(
                    soft[noise] - soft[1.0], abs=2e-4
                )
                assert values["large"] == pytest.approx(claim[noise], abs=2e-3)


def test_unclear_gain_doubles_the_starts_once(parent):
    huge_error = lambda values: (0.0, 1.0)
    with patch.object(pilot, "clustered", huge_error):
        result = pilot.test_a(parent, 1, SMALL)
    assert (result["starts"], result["clear"]) == (16, False)
    with patch.object(pilot, "clustered", lambda values: (10.0, 1.0)):
        result = pilot.test_a(parent, 1, SMALL)
    assert (result["starts"], result["clear"]) == (8, True)


@pytest.mark.parametrize(
    "environment, wrong", [("humanoid-run", 0.95), ("myo-key-turn", 0.99)]
)
def test_critic_at_another_discount_is_refused(parent, environment, wrong):
    identity = {**parent.identity, "environment": environment}
    other = dataclasses.replace(parent, identity=identity, gamma=wrong)
    with pytest.raises(ValueError, match="discount"):
        pilot.test_a(other, 1, SMALL)


def test_each_environment_has_its_training_discount():
    assert pilot.DISCOUNTS == {
        "dog-run": 0.99,
        "humanoid-run": 0.99,
        "myo-key-turn": 0.95,
        "myo-pen-twirl": 0.95,
    }


SPREAD = {"small": 1.0, "large": 3.0}


def test_all_arms_start_equal_and_critics_stay_frozen(parent):
    before = jax.tree.map(np.array, parent.critics)
    start = jax.tree.map(np.array, parent.actor)
    saved_actors, _ = pilot.train_arms(parent, SPREAD, SMALL)
    equal = lambda a, b: jax.tree.map(np.testing.assert_array_equal, a, b)
    equal(before, parent.critics)
    equal(start, parent.actor)
    assert set(saved_actors) == {3, 6}
    for arms in saved_actors.values():
        assert list(arms) == [0, 1, 2, 3, 4, 5]
        equal(arms[0].params, start.params)
        assert int(arms[0].update_step) == int(start.update_step)
    assert {
        int(saved_actors[6][a].update_step - start.update_step) for a in range(1, 6)
    } == {6}
    # equal starts: with zero updates every arm is the untouched parent
    none = dataclasses.replace(SMALL, updates=0, saves=(0,), main_update=0)
    for actor in pilot.train_arms(parent, SPREAD, none)[0][0].values():
        equal(actor.params, start.params)
        equal(actor.opt_state, start.opt_state)


def test_compiled_arms_match_plain_actor_updates(parent):
    """The joint scan equals one ordinary SAC actor step after another."""
    trained, _ = pilot.train_arms(parent, SPREAD, SMALL)
    q = {name: split.critic_q(c) for name, c in parent.critics.items()}
    actors = {arm: parent.actor for arm in pilot.ARMS}
    alphas = dict.fromkeys(pilot.ARMS, parent.alpha)
    alphas[5] = parent.alpha * SPREAD["large"] / SPREAD["small"]
    for obs, key in zip(*pilot.replay_batches(parent, SMALL)):
        action_key, slope_key = jax.random.split(key)
        mean, std = split.policy(parent.actor, obs)
        g = {
            name: split.smoothed_slope(
                f, obs, mean, std, slope_key, SMALL.slope_samples
            )
            for name, f in q.items()
        }
        for arm, (line, brakes) in pilot.ARMS.items():

            def critic(observations, actions):
                return split.mixed_q(
                    q[line],
                    q[brakes],
                    observations,
                    actions,
                    jnp.tanh(mean),
                    g[line],
                    g[brakes],
                )

            actors[arm], _ = update_actor(
                action_key,
                actors[arm],
                critic,
                lambda: alphas[arm],
                {"observation": obs},
                False,
            )
    for arm, actor in actors.items():
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, atol=2e-6),
            actor.params,
            trained[6][arm].params,
        )


def test_evaluation_matches_a_plain_loop_for_every_kind_of_policy(parent):
    actors = [
        parent.actor.replace(params=jax.tree.map(lambda x: x * s, parent.actor.params))
        for s in (1.0, 1.1, 0.9)
    ]
    names, rule = zip(
        ("noisy", (1, 1, 1.0, 1.0)),
        ("mean", (2, 2, 0.0, 1.0)),
        ("cross", (1, 2, 1.0, 1.0)),
        ("path", (2, 2, 0.0, 0.25)),
    )
    kwargs = {**load.env_args(parent.cfg), "max_episode_steps": 12}
    seeds = [21, 22]
    fast = pilot.evaluate_policies(
        parent, actors, dict(zip(names, rule)), seeds, 2, 3, kwargs
    )
    kwargs.pop("seed")
    for name, (i, j, noise, move) in zip(names, rule):
        for column, seed in enumerate(seeds):
            env, total = _make_one_env(**kwargs, seed=seed), 0.0
            obs, _ = env.reset()
            for step in range(6):
                z = jnp.asarray(parent.normalize(obs[None]), jnp.float32)
                parts = [split.policy(a, z) for a in actors]
                key = jax.random.fold_in(jax.random.PRNGKey(seed), 0)
                eps = jax.random.normal(
                    jax.random.fold_in(key, step), parts[0][0].shape[1:]
                )
                action = jnp.tanh(parts[i][0] + noise * parts[j][1] * eps)
                action = (1 - move) * jnp.tanh(parts[0][0]) + move * action
                obs, reward, _, truncated, _ = env.step(np.asarray(action[0]))
                total += reward
            assert truncated
            env.close()
            np.testing.assert_allclose(fast[name][column], total, rtol=1e-3, atol=1e-6)


def test_swap_test_reports_every_planned_policy(parent):
    result, saved_actors = pilot.test_b(parent, SPREAD, 1, SMALL)
    assert set(result["returns"]) == {
        *(f"arm{a}_{kind}" for a in range(6) for kind in ("noisy", "mean")),
        "mean1_noise2",
        "mean2_noise1",
        *(f"path{a}_{f}" for a in (1, 2) for f in (0.25, 0.5, 0.75)),
    }
    assert all(len(v) == SMALL.evaluation_episodes for v in result["returns"].values())
    assert result["temperatures"]["arm5"] == pytest.approx(3 * parent.alpha)
    assert set(result["path_claims"]["arm2"]) == {"0.25", "0.5", "0.75", "1.0"}
    assert set(saved_actors) == set(SMALL.saves)
    json.dumps(result, allow_nan=False)


def test_screen_compares_the_untouched_parent_with_random_actions(parent):
    result = pilot.screen(parent, 1, SMALL)
    returns = result["returns"]
    assert set(returns) == {"parent_noisy", "parent_mean", "random"}
    gap = np.mean(returns["parent_noisy"]) - np.mean(returns["random"])
    error = np.sqrt(
        sum(np.var(returns[k], ddof=1) / 2 for k in ("parent_noisy", "random"))
    )
    assert result["usable"] == (gap > 3 * error)
    again, _ = pilot.test_b(parent, SPREAD, 2, SMALL)
    assert again["returns"]["arm0_noisy"] == returns["parent_noisy"]


def table(environments=gates.ENVIRONMENTS, **changes):
    """Made-up parents that pass every line; changes hold one value per parent."""
    rows = []
    for environment in environments:
        for seed in (3, 4, 5):
            for reference in ("reference_small", "reference_large"):
                rows.append(
                    dict(
                        environment=environment,
                        seed=seed,
                        reference_regime=reference,
                        clear=True,
                        real_gain=10.0,
                        claim={"small": 9.0, "large": 5.0},
                        spread={"small": 1.0, "large": 1.0},
                        check=1000.0,
                        arms=[1000.0, 900.0, 600.0, 840.0, 660.0, 650.0],
                    )
                )
    for key, values in changes.items():
        for row, value in zip(rows, values):
            row[key] = value
    return rows


LOCOMOTION = gates.ENVIRONMENTS[:2]
BAD_CLAIM = {"small": 5.0, "large": 9.0}
BRAKES_FAIL = [1000.0, 900.0, 600.0, 640.0, 860.0, 650.0]  # damage follows the line


def test_all_lines_pass_gives_go():
    result = gates.gates(table())
    assert result["decision"] == "GO"
    assert result["values"]["median_brake_share"] == pytest.approx(0.8)
    assert all(result["lines"].values())


def spread_out(value, count, total=24):
    """`count` failing parents, no environment holding more than two extra."""
    order = [i + 6 * j for i in range(6) for j in range(total // 6)][:count]
    good = table(LOCOMOTION if total == 12 else gates.ENVIRONMENTS)
    return lambda key: [value if i in order else good[i][key] for i in range(total)]


@pytest.mark.parametrize(
    "key, value, line",
    [
        ("claim", BAD_CLAIM, "large_claim_below_small"),
        ("claim", {"small": 14.0, "large": 11.0}, "large_claim_below_real"),
        ("arms", [1000.0, 900.0, 600.0, 580.0, 920.0, 650.0], "brake_share_positive"),
        ("clear", False, "large_claim_below_small"),
    ],
)
def test_nineteen_of_twenty_four_fails_and_twenty_passes(key, value, line):
    fail, passing = (
        gates.gates(table(**{key: spread_out(value, n)(key)})) for n in (5, 4)
    )
    assert (fail["decision"], fail["lines"][line]) == ("NO-GO", False)
    assert (passing["decision"], passing["lines"][line]) == ("GO", True)


def test_direction_after_spread_scaling_needs_eighteen():
    steep = {"small": 1.0, "large": 0.4}
    for count, ok in ((7, False), (6, True)):
        result = gates.gates(table(spread=spread_out(steep, count)("spread")))
        assert result["lines"]["direction_after_spread_scaling"] is ok


@pytest.mark.parametrize(
    "changes, line",
    [
        (dict(claim=[{"small": 9.0, "large": 8.0}] * 24), "median_claim_ratio"),
        (dict(claim=[BAD_CLAIM] * 3), "each_environment"),
        (dict(arms=[BRAKES_FAIL] * 24), "median_brake_share"),
        (
            dict(arms=[[1000.0, 900.0, 600.0, 840.0, 660.0, 750.0]] * 24),
            "arm5_closes_less_than_half",
        ),
    ],
)
def test_each_remaining_line_can_stop_a_go(changes, line):
    result = gates.gates(table(**changes))
    assert (result["decision"], result["lines"][line]) == ("NO-GO", False)


@pytest.mark.parametrize(
    "changes",
    [
        dict(check=[1060.0]),
        dict(arms=spread_out([1000.0, 600.0, 900.0, 840.0, 660.0, 650.0], 5)("arms")),
        dict(arms=[[1000.0, 900.0, 850.0, 880.0, 860.0, 855.0]] * 24),
    ],
)
def test_failed_validity_check_is_inconclusive(changes):
    assert gates.gates(table(**changes))["decision"] == "INCONCLUSIVE"
    assert (
        gates.stage1(table(LOCOMOTION, **{k: v[:12] for k, v in changes.items()}))[
            "decision"
        ]
        == "INCONCLUSIVE"
    )


def test_go_needs_the_exact_set_of_parents():
    with pytest.raises(ValueError, match="24 parents"):
        gates.gates(table()[:-1])
    with pytest.raises(ValueError, match="24 parents"):
        gates.gates(table()[:-1] + table()[:1])
    with pytest.raises(ValueError, match="12 parents"):
        gates.stage1(table())
    with pytest.raises(ValueError, match="nonfinite"):
        gates.gates(table(real_gain=[float("nan")]))


def test_undefined_ratios_count_against_the_claim():
    claims = [{"small": -1.0, "large": -0.5}] * 13  # plain division would say 0.5
    result = gates.gates(table(claim=claims))
    assert result["lines"]["median_claim_ratio"] is False
    json.dumps(result, allow_nan=False)


def stage1(**changes):
    return gates.stage1(table(LOCOMOTION, **changes))


def test_stage_one_clear_pass_is_never_a_go():
    result = stage1()
    assert result["stage"] == "INTERIM stage 1, not a GO or NO-GO"
    assert result["decision"] == "CLEAR PASS"
    assert result["action"].startswith("Run stage 2")
    # the original 12-parent line: 10 of 12 passes, 9 of 12 does not
    assert (
        stage1(claim=spread_out(BAD_CLAIM, 2, 12)("claim"))["decision"] == "CLEAR PASS"
    )
    nine = stage1(claim=spread_out(BAD_CLAIM, 3, 12)("claim"))
    assert nine["decision"] == "PARTLY THERE"


def test_stage_one_partly_there_needs_eight_and_a_quarter():
    eight = spread_out(BAD_CLAIM, 4, 12)("claim")
    seven = spread_out(BAD_CLAIM, 5, 12)("claim")
    weak = [[1000.0, 900.0, 600.0, 700.0, 800.0, 650.0]] * 12  # brake share 1/3
    none = [[1000.0, 900.0, 600.0, 675.0, 825.0, 650.0]] * 12  # brake share 1/4
    assert stage1(claim=eight)["decision"] == "PARTLY THERE"
    assert stage1(claim=eight, arms=weak)["decision"] == "PARTLY THERE"
    assert stage1(claim=eight, arms=weak)["action"].startswith("Wait")
    assert stage1(claim=eight, arms=none)["decision"] == "NO SIGNAL"
    assert stage1(claim=seven)["decision"] == "NO SIGNAL"
    assert stage1(claim=seven)["action"] == "Stop"


def test_stage_one_runs_test_b_from_eight_even_when_gate_a_fails():
    def only_a(count):
        rows = table(LOCOMOTION, claim=spread_out(BAD_CLAIM, count, 12)("claim"))
        return gates.stage1([{**r, "arms": None, "check": None} for r in rows])

    eight, seven = only_a(4), only_a(5)
    assert eight["lines"]["large_claim_below_small"] is False
    assert (eight["decision"], eight["action"]) == (
        "PENDING",
        "Run Test B on the 12 stage-1 parents",
    )
    assert (seven["decision"], seven["action"]) == ("NO SIGNAL", "Stop")


def test_final_decision_refuses_parents_without_test_b():
    with pytest.raises(ValueError, match="Test B"):
        gates.gates(table(arms=[None]))


@pytest.fixture
def command(saved, tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "code_commit", lambda: "pilot-commit")

    def run(stage, results=tmp_path / "results"):
        arguments = ["--stage", stage, "--run-dir", str(saved[0]), "--workers", "1"]
        arguments += [
            "--exp2-commit",
            saved[1].source_commit,
            "--results",
            str(results),
        ]
        pilot.main(arguments, SMALL)
        return results / saved[0].name

    return run


def test_command_runs_in_order_and_resumes_finished_parents(command, monkeypatch):
    with pytest.raises(ValueError, match="screen"):
        command("a")
    monkeypatch.setattr(
        pilot, "screen", lambda *_: {"usable": True, "returns": {"parent_noisy": [1.0]}}
    )
    monkeypatch.setattr(pilot, "test_a", lambda *_: {"spread": SPREAD})
    out = command("screen")
    with pytest.raises(ValueError, match="Test A"):
        command("b")
    command("a")
    monkeypatch.setattr(
        pilot, "test_a", lambda *_: pytest.fail("finished stage was rerun")
    )
    before = (out / "a.json").read_bytes()
    command("a")
    assert (out / "a.json").read_bytes() == before
    record = json.loads(before)
    assert record["source"]["pilot_commit"] == "pilot-commit"
    assert record["budget"]["episodes"] == SMALL.episodes
    assert record["identity"] == IDENTITY
    assert len(record["provenance"]["files_sha256"]) > 5
    assert record["config"]["env_name"] == "humanoid-run"
    monkeypatch.setattr(pilot, "code_commit", lambda: "another-commit")
    for stage in ("a", "b"):
        with pytest.raises(ValueError, match="another commit"):
            command(stage)


def test_an_unusable_parent_stops_before_test_a(command, monkeypatch):
    monkeypatch.setattr(pilot, "screen", lambda *_: {"usable": False})
    command("screen")
    with pytest.raises(ValueError, match="replace"):
        command("a")


def test_test_b_refuses_another_cpu_than_the_screens(command, monkeypatch):
    returns = {"parent_noisy": [1.0]}
    monkeypatch.setattr(pilot, "screen", lambda *_: {"usable": True, "returns": returns})
    monkeypatch.setattr(pilot, "test_a", lambda *_: {"spread": SPREAD})
    command("screen")
    monkeypatch.setattr(pilot, "cpu_model", lambda: "another-cpu")
    command("a")
    with pytest.raises(ValueError, match="CPU model of the screen"):
        command("b")


def test_made_up_parent_runs_end_to_end_into_the_gate_reader(command, monkeypatch):
    measure = pilot.screen  # an untrained actor can lose to random actions
    monkeypatch.setattr(pilot, "screen", lambda *a: {**measure(*a), "usable": True})
    for stage in ("screen", "a", "b"):
        out = command(stage)
    rows = gates.read_rows(out.parent, gates.STAGE1_ENVIRONMENTS)
    assert len(rows) == 1 and len(rows[0]["arms"]) == 6
    assert rows[0]["arms"][0] == rows[0]["check"]
    assert gates.read_rows(out.parent, ("dog-run",)) == []
    with pytest.raises(ValueError, match="12 parents"):
        gates.stage1(rows)


def test_overlapping_gpu_and_simulator_work_changes_no_result(parent):
    """Waiting for every critic result before the next step gives the same numbers."""
    fast_a = pilot.test_a(parent, 1, SMALL)
    fast_b, fast_actors = pilot.test_b(parent, SPREAD, 1, SMALL)
    batch, train = pilot._noise_batch, pilot.train_arms

    def finished_batch(*args):
        values = batch(*args)()
        return lambda: values

    def finished_training(*args):
        return jax.block_until_ready(train(*args))

    with (
        patch.object(pilot, "_noise_batch", finished_batch),
        patch.object(pilot, "train_arms", finished_training),
    ):
        assert pilot.test_a(parent, 1, SMALL) == fast_a
        slow_b, slow_actors = pilot.test_b(parent, SPREAD, 1, SMALL)
    assert slow_b == fast_b
    jax.tree.map(np.testing.assert_array_equal, slow_actors, fast_actors)
