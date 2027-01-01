"""Application study: features, sliced networks, normaliser, replay and the vmapped learner."""

import flax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from application import agent, config
from application.features import Features, Maps
from application.state import state_slices
from scale_rl.agents.sac.sac_agent import _sac_update
from scale_rl.agents.wrappers.utils import RunningMeanStd

ROVERS, CAPACITY = 4, 64
SMALL = [
    "critic_hidden_dim=16",
    "critic_num_blocks=1",
    "actor_hidden_dim=8",
    "history=3",
    "buffer.sample_batch_size=8",
    f"env.num_train_envs={ROVERS}",
    "diagnostics.kl_reference_size=8",
]


def make(info="privileged_obs", seeds=(101,), extra=()):
    cfg = config.compose(overrides=[*SMALL, f"info={info}", f"seeds=[{','.join(map(str, seeds))}]", *extra])
    rng = np.random.default_rng(0)
    f = lambda *shape: jnp.asarray(rng.random(shape), jnp.float32)
    maps = Maps(
        -60 - 40 * f(3, 2, 100, 100),
        (f(3, 100, 100) > 0.8).astype(jnp.float32),
        f(3, 100, 100),
        3 * f(3, 2, 100, 100),
        10 * f(3, 2, 2),
        10 * f(3, 2, 2),
    )
    features = Features(cfg, 0.1)
    return cfg, features, maps, agent.Learner(cfg, features, maps, (3, 2, 5, 2))


def rows(n, seed=0, history=3):
    """Random compact states [n, state_dim]."""
    rng = np.random.default_rng(seed)
    slices, dim = state_slices(history, 36)
    s = rng.normal(size=(n, dim))
    s[:, slices["pose"]] = rng.uniform(0, 10, (n, 3))
    s[:, slices["rssi"]] = rng.uniform(-100, -50, (n, history))
    s[:, slices["count"]] = rng.integers(1, history + 1, (n, 1))
    for key, high in (("layout", 3), ("goal", 2), ("base", 2)):
        s[:, slices[key]] = rng.integers(0, high, (n, 1))
    return jnp.asarray(s, jnp.float32)


def transition(n, seed):
    rng = np.random.default_rng(seed)
    return {
        "state": rows(n, seed),
        "next": rows(n, seed + 1),
        "action": jnp.asarray(rng.uniform(-1, 1, (n, 2)), jnp.float32),
        "reward": jnp.asarray(rng.normal(size=n), jnp.float32),
        "terminated": jnp.asarray(rng.random(n) < 0.3, jnp.float32),
        "truncated": jnp.zeros(n),
    }


def filled(learner, seeds):
    s = learner.init(CAPACITY)
    trees = [transition(CAPACITY, 10 * int(seed)) for seed in seeds]
    return s.replace(replay=jax.tree.map(lambda *x: jnp.stack(x), *trees))


def close(a, b, rtol=0, atol=0):
    jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, rtol=rtol, atol=atol), a, b)


def test_features_values():
    cfg, features, maps, _ = make()
    state = rows(50)
    out = np.asarray(features.observe(state, maps))
    assert out.shape == (50, features.dim) and features.dim == 2 + 2 + 36 + 6 + 4 + 3 + 2 + 2 + 1 + 512
    ch = lambda name: out[:, slice(*features.channels[name])]
    s = {k: np.asarray(state[:, v]) for k, v in features.slices.items()}
    for i in range(50):
        layout, goal, base = (int(s[k][i, 0]) for k in ("layout", "goal", "base"))
        x, y, yaw = s["pose"][i]
        d = np.asarray(maps.goals[layout, goal]) - (x, y)
        # Rotating the goal back by the heading gives its bearing in the robot frame.
        assert np.allclose(
            ch("goal_rel")[i],
            np.hypot(*d) * np.array([np.cos(np.arctan2(d[1], d[0]) - yaw), np.sin(np.arctan2(d[1], d[0]) - yaw)]),
            atol=1e-4,
        )
        n = int(s["count"][i, 0])
        assert ch("rssi_mask")[i].tolist() == [0.0] * (3 - n) + [1.0] * n
        assert np.allclose(ch("rssi")[i], np.where(ch("rssi_mask")[i] > 0, s["rssi"][i] + 80, 0), atol=1e-4)
        # The crop's cell 1.125 m ahead and 0.375 m to the left.
        row, col = 12, 9
        px = x + np.cos(yaw) * 1.125 - np.sin(yaw) * 0.375
        py = y + np.sin(yaw) * 1.125 + np.cos(yaw) * 0.375
        r, c = int(np.floor(py / 0.1)), int(np.floor(px / 0.1))
        inside = 0 <= r < 100 and 0 <= c < 100
        if min(py / 0.1 % 1, px / 0.1 % 1) > 1e-3 and max(py / 0.1 % 1, px / 0.1 % 1) < 0.999:
            assert ch("obstacles")[i, row * 16 + col] == (maps.occupied[layout, r, c] if inside else 1)
            assert np.isclose(
                ch("radio")[i, row * 16 + col], (maps.rssi[layout, base, r, c] if inside else -110) + 80, atol=1e-4
            )
    truth = np.asarray(features.truths(state, maps))
    assert truth.shape == (50, len(features.TRUTHS)) and np.allclose(truth[:, 3], s["friction"][:, 0])


@pytest.mark.parametrize("info", (*config.INFO_TYPES, *config.TRIAL_INFO_TYPES))
def test_no_leak(info):
    """Privileged values never reach the deployed actor or the symmetric critic; the critic sees what it should."""
    cfg, features, maps, learner = make(info)
    _, actor, critic, _, _ = agent.init_networks(cfg, features, 101)
    obs = jax.random.normal(jax.random.PRNGKey(0), (features.dim,))
    act = lambda o: actor(observations=o[None], temperature=1.0).distribution.mean().sum()
    q = lambda o: jnp.sum(critic(observations=o[None], actions=jnp.zeros((1, 2))))
    reads = {
        k: {name for name, (a, b) in features.channels.items() if np.any(np.asarray(jax.grad(f)(obs))[a:b])}
        for k, f in (("actor", act), ("critic", q))
    }
    observed = {"goal_rel", "odometry", "scan", "rssi", "rssi_mask"}
    truth = {"pose", "velocity", "goal", "base", "friction", "radio", "obstacles"}
    everything = observed | truth
    assert reads["actor"] == (everything if info == "oracle_obs" else observed)
    assert (
        reads["critic"]
        == {
            "symmetric": observed,
            "privileged_obs": everything - {"rssi", "rssi_mask"},  # the pilot's fault: it once read truth only
            "privileged_obs_nomaps": everything - {"rssi", "rssi_mask", "radio", "obstacles"},
            "privileged_history_obs": everything,
            "oracle_obs": everything,
        }[info]
    )


def test_normalizer_matches_core():
    x = np.random.default_rng(0).normal(3, 5, (10, 16, 7)).astype(np.float32)
    ours, core = agent.Normalizer.create(7), RunningMeanStd(shape=(7,))
    for batch in x:
        ours = ours.update(jnp.asarray(batch))
        core.update(batch)
    np.testing.assert_allclose(ours.mean, core.mean, rtol=1e-5)
    np.testing.assert_allclose(ours.var, core.var, rtol=1e-5)
    np.testing.assert_allclose(ours.count, core.count, rtol=1e-6)


def test_updates_equal_the_core_update():
    """The learner's 8 updates equal 8 calls of the core _sac_update with core networks on sliced inputs."""
    cfg, features, maps, learner = make("privileged_obs")
    s = agent.take(filled(learner, (101,)), 0)
    s = s.replace(
        churn_reference=learner._reference(s, 1, 0, CAPACITY, 8), kl_reference=learner._reference(s, 5, 0, CAPACITY, 8)
    )
    new, info = jax.jit(learner._update, static_argnums=(1, 2, 3))(s, 4, 0, CAPACITY)
    actor_view, critic_view = features.inputs("privileged_obs")
    batches = learner.batches(s, jax.random.fold_in(jax.random.fold_in(s.data_key, agent.BATCH), 4), (8, 8), CAPACITY)

    # Core networks take one observation, so give the actor and critic their own through a core-class pair.
    from scale_rl.agents.sac.sac_network import SACActor, SACClippedDoubleCritic

    class View(flax.linen.Module):
        inner: flax.linen.Module
        columns: tuple

        @flax.linen.compact
        def __call__(self, observations, *args, **kw):
            return self.inner(observations[:, np.array(self.columns)], *args, **kw)

    core_actor = SACActor("residual", 1, 8, 2, jnp.float32)
    core_critic = SACClippedDoubleCritic("residual", 1, 16, jnp.float32)
    wrap = lambda net, view: net.replace(
        network_def=View({"a": core_actor, "c": core_critic}[view[0]], view[1]),
        params={"inner": net.params},
        opt_state=net.tx.init({"inner": net.params}) if net.tx else None,
    )
    actor, critic, target = (
        wrap(s.actor, ("a", actor_view)),
        wrap(s.critic, ("c", critic_view)),
        wrap(s.target_critic, ("c", critic_view)),
    )
    rng, temperature, losses = s.rng, s.temperature, []
    for i in range(8):
        rng, k1, k2 = jax.random.split(rng, 3)
        actor, critic, target, temperature, out = _sac_update(
            k1,
            k2,
            actor,
            critic,
            target,
            temperature,
            jax.tree.map(lambda x: x[i], batches),
            0.99,
            1,
            True,
            0.005,
            -1.0,
            {"observation": s.churn_reference},
            0.99,
            s.kl_reference,
        )
        losses.append(out)
    for key in losses[0]:
        np.testing.assert_allclose(info[key], [x[key] for x in losses], rtol=2e-3, atol=2e-5, err_msg=key)
    close(new.actor.params, actor.params["inner"], rtol=1e-3, atol=1e-5)
    close(new.critic.params, critic.params["inner"], rtol=1e-3, atol=1e-5)
    close(new.target_critic.params, target.params["inner"], rtol=1e-3, atol=1e-5)


def test_symmetric_networks_are_the_core_initialisation():
    from scale_rl.agents.sac.sac_agent import _init_sac_networks

    cfg, features, *_ = make("symmetric")
    _, actor, critic, target, temperature = agent.init_networks(cfg, features, 101)
    core = _init_sac_networks(len(features.inputs("symmetric")[0]), 2, agent.sac_config(cfg, 101))
    for ours, theirs in zip((actor, critic, target, temperature), core[1:5]):
        close(ours.params, theirs.params)


def test_vmapped_seeds_match_single_seeds():
    def run(seeds):
        cfg, _, _, learner = make("privileged_history_obs", seeds)
        s = filled(learner, seeds)
        s = s.replace(
            churn_reference=learner.churn_reference(s, 0, CAPACITY), kl_reference=learner.kl_reference(s, 0, CAPACITY)
        )
        for k in range(3):
            pick = lambda seed: transition(ROVERS, 1000 * seed + k)
            t = jax.tree.map(lambda *x: jnp.stack(x), *[pick(x) for x in seeds])
            s, action, episodes, noise, info = learner.step(s, t, t["next"], ROVERS * (k + 1), 8 * k, CAPACITY)
        return s, action, episodes, noise, info

    both, one, two = run((101, 102)), run((101,)), run((102,))
    for i, single in enumerate((one, two)):
        assert np.array_equal(both[2][i], single[2][0]) and np.array_equal(both[3][i], single[3][0])
        np.testing.assert_allclose(both[1][i], single[1][0], atol=1e-3)
        close(agent.take(both[0], i).critic.params, agent.take(single[0], 0).critic.params, atol=2e-5)
        close(agent.take(both[0], i).replay, agent.take(single[0], 0).replay)
    assert not np.allclose(both[2][0], both[2][1])


def test_gradient_cosine_is_really_skipped_under_vmap():
    cfg, _, _, learner = make(seeds=(101, 102))
    s = filled(learner, (101, 102))
    t = jax.tree.map(lambda x: jnp.stack([x, x]), transition(ROVERS, 0))
    text = str(jax.make_jaxpr(learner.step)(s, t, t["next"], 4, 0, CAPACITY))
    assert "cond[" in text
    *_, info = learner.step(s, t, t["next"], 4, 0, CAPACITY)
    cosine = np.asarray(info["train/actor_grad_cosine"])
    assert np.isfinite(cosine[:, 0]).all() and np.isnan(cosine[:, 1:]).all()


def test_collect_stores_and_explores():
    cfg, _, _, learner = make()
    s = learner.init(CAPACITY)
    t = jax.tree.map(lambda x: x[None], transition(ROVERS, 0))
    s, action, episodes, noise = learner.collect(s, t, t["state"], 0, True)
    assert not np.any(s.replay["state"]) and np.isclose(s.normalizer.count[0], ROVERS, atol=1e-3)
    s, action, episodes, noise = learner.collect(s, t, t["next"], ROVERS, False)
    np.testing.assert_array_equal(s.replay["state"][0, :ROVERS], t["state"][0])
    assert not np.any(s.replay["state"][0, ROVERS:])
    assert np.abs(action).max() <= 1 and action.shape == (1, ROVERS, 2)
    layout, goal, start, base, yaw, friction = np.asarray(learner.draw(jax.random.PRNGKey(0), (5000,))).T
    for ids, n in ((layout, 3), (goal, 2), (start, 5), (base, 2)):
        assert set(ids) == set(range(n))
    assert friction.min() >= 0.2 and friction.max() <= 0.8 and yaw.min() < -3 and yaw.max() > 3


def test_fit_critic_learns_and_can_be_split():
    cfg, _, _, learner = make("symmetric")
    s = filled(learner, (101,))
    before = jax.tree.map(np.array, (s.actor.params, s.temperature.params, s.critic.params))
    critic, target, info = learner.fit_critic(s, 0, CAPACITY, 200)
    close(before, (s.actor.params, s.temperature.params, s.critic.params))
    loss = np.asarray(info["train/critic_loss"])[0]
    assert loss.shape == (200,) and loss[-20:].mean() < loss[:20].mean()
    # Two halves equal one call: the fit can be split across host calls.
    for first in (0, 100):
        half, half_target, _ = learner.fit_critic(s, first, CAPACITY, 100)
        s = s.replace(critic=half, target_critic=half_target)
    close(s.critic.params, critic.params, atol=1e-5)
    close(s.target_critic.params, target.params, atol=1e-5)


def test_dense_dot_is_the_default_dot_general():
    from scale_rl.networks.layers import dense_dot

    rng = np.random.default_rng(0)
    x, kernel, weight = (jnp.asarray(rng.normal(size=s), jnp.float32) for s in ((8, 5), (5, 7), (8, 7)))
    dims = (((1,), (0,)), ((), ()))
    run = lambda f: jax.value_and_grad(lambda x, k: (f(x, k, dims) * weight).sum(), (0, 1))(x, kernel)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5), run(dense_dot), run(jax.lax.dot_general))
