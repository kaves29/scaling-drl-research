"""Application study: episode metrics and diagnostics against the core functions and hand-made cases."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from application import agent, diagnostics, episodes
from application.state import COL
from experiments.exp12 import probe as core_probe
from experiments.exp12.run_probes import run_probe_networks
from scale_rl.agents.sac.sac_update import get_actor_with_metrics, get_critic_with_metrics
from tests.test_app_learner import CAPACITY, filled, make, transition

PROBE = [
    "probe.rounds=2",
    "probe.steps=20",
    "probe.pool_size=64",
    "probe.batch_size=8",
    "probe.eval_chunk=32",
    "checks.probe_pool=64",
    "checks.td_batch=32",
    "probe.target_scale=10.0",
]  # the real 1e5 turns float rounding (vmap or not) into 1e-2 rad of target phase


def setup(info="privileged_history_obs", seeds=(101, 102)):
    cfg, features, maps, learner = make(info, seeds, PROBE)
    return cfg, features, learner, diagnostics.Diagnostics(cfg, features, learner), filled(learner, seeds)


def test_network_metrics_equal_core():
    cfg, features, learner, diag, s = setup()
    ours = diag.network_metrics(s, 5, CAPACITY)
    for i in range(2):
        one = agent.take(s, i)
        batch = learner.batches(one, diag.key(one, diagnostics.METRICS, 5), (learner.batch,), CAPACITY)
        core = {
            **get_actor_with_metrics(one.actor, batch),
            **get_critic_with_metrics(None, one.actor, one.critic, batch, True),
        }
        assert set(core) == set(ours)
        for key, value in core.items():
            assert np.isclose(float(ours[key][i]), float(value), rtol=1e-4), key


def reference_td(actor, temperature, critic, target, batch, key, gamma):
    """td_residuals of origin/exp2-official (heldout_td.py), twin case."""
    dist = actor(observations=batch["next_observation"])
    next_actions = dist.sample(seed=key)
    logp = dist.log_prob(next_actions).reshape(-1)
    next_q = jnp.minimum(*target(observations=batch["next_observation"], actions=next_actions))
    pred = jnp.minimum(*critic(observations=batch["observation"], actions=batch["action"]))
    return pred.reshape(-1) - (
        batch["reward"] + gamma * (1.0 - batch["terminated"]) * (next_q.reshape(-1) - temperature() * logp)
    )


def reference_mc(reward, terminated, truncated, bootstrap, gamma):
    """mc_returns of origin/exp2-official (official_exp2.py)."""
    returns, running = np.empty(len(reward)), 0.0
    for t in range(len(reward) - 1, -1, -1):
        if terminated[t]:
            running = 0.0
        elif truncated[t] or t == len(reward) - 1:
            running = bootstrap[t]
        running = reward[t] + gamma * running
        returns[t] = running
    return returns


def test_td_and_mc_match_the_official_exp2_formulas():
    cfg, features, learner, diag, s = setup()
    one = agent.take(s, 0)
    batch = learner.as_batch(one, transition(16, 3))
    key = jax.random.PRNGKey(1)
    np.testing.assert_allclose(
        diag._residual(one, batch, key),
        reference_td(one.actor, one.temperature, one.critic, one.target_critic, batch, key, 0.99),
        rtol=1e-4,
        atol=1e-5,
    )
    rng = np.random.default_rng(0)
    r, b = rng.normal(size=(2, 40, 3))
    end = rng.random((40, 3)) < 0.1
    cut = (rng.random((40, 3)) < 0.1) & ~end
    ours, complete = diagnostics.mc_returns(r, end, cut, b, 0.99)
    for i in range(3):
        np.testing.assert_allclose(ours[:, i], reference_mc(r[:, i], end[:, i], cut[:, i], b[:, i], 0.99))
        for t in range(40):
            stops = [k for k in range(t, 40) if end[k, i] or cut[k, i]]
            assert complete[t, i] == (bool(stops) and bool(end[stops[0], i]))


def test_heldout_metrics():
    cfg, features, learner, diag, s = setup()
    h = jax.tree.map(lambda x: x.reshape(2, 5, 4, *x.shape[1:]), transition(40, 7))
    own = diag.validation_rows(s, 16, CAPACITY)
    other = jax.tree.map(lambda x: x[::-1], own)
    metrics, arrays = diag.heldout(s, h, other, 16, CAPACITY)
    assert len(metrics) == 2 and arrays["mc_return"].shape == (2, 5, 4)
    assert all(np.isfinite(v) for v in metrics[0].values())
    assert np.isclose(
        metrics[0]["supplementary/gap1"] * metrics[0]["supplementary/gap2"], metrics[0]["supplementary/gap_total"]
    )
    # The same seed alone in its process, with the rows that the other seed's process saved: the same numbers.
    diag = setup(seeds=(101,))[3]
    first = lambda tree: jax.tree.map(lambda x: x[:1], tree)
    alone, _ = diag.heldout(first(s), first(h), first(other), 16, CAPACITY)
    for key in ("supplementary/td_V", "supplementary/td_D", "supplementary/td_H"):
        assert np.isclose(alone[0][key], metrics[0][key], rtol=1e-5), key
    nobody, _ = diag.heldout(first(s), first(h), None, 16, CAPACITY)
    assert np.isnan(nobody[0]["supplementary/td_V"]) and np.isfinite(nobody[0]["supplementary/td_H"])


def test_plasticity_equals_core_probe():
    cfg, features, learner, diag, s = setup("privileged_obs")
    fresh = jax.tree.map(lambda x: x[::-1], s.critic.params)  # any other weights
    ours, raw = diag.plasticity(s, fresh, 2, CAPACITY)

    class Buffer:
        _num_in_buffer = CAPACITY

    columns = np.array(features.inputs("privileged_obs")[1])
    for i, seed in enumerate((101, 102)):
        one = agent.take(s, i)
        Buffer._observations = np.asarray(learner.normalized(one, one.replay["state"]))[:, columns]
        Buffer._actions = np.asarray(one.replay["action"])
        from experiments.exp12.twin import network_def

        core = run_probe_networks(
            object(),
            Buffer,
            network_def(s.critic.network_def),
            {
                "current": (s.critic.network_def, one.critic.params),
                "fresh": (s.critic.network_def, agent.take(fresh, i)),
            },
            diag.probe_tx,
            None,
            seed,
            2,
            diag.probe_cfg,
        )
        np.testing.assert_allclose(raw[i]["current_score"], core["current"]["score"], rtol=2e-3, atol=2e-4)
        np.testing.assert_allclose(ours[i]["probe/loss_iqm"], core_probe.summarize(core)["loss_iqm"], atol=5e-4)


def test_ridge_r2():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 30)).astype(np.float32)
    y = np.stack([x @ rng.normal(size=30) + 3, rng.normal(size=2000), x[:, 0] ** 2], 1).astype(np.float32)
    r2 = diagnostics.ridge_r2(jnp.asarray(x), jnp.asarray(y), jnp.arange(2000) % 5 == 0, 1e-3)
    assert r2[0] > 0.999 and abs(r2[1]) < 0.1 and abs(r2[2]) < 0.1


@pytest.mark.parametrize("info", ["symmetric", "privileged_obs", "privileged_history_obs", "oracle_obs"])
def test_probes_teaching_and_shares(info):
    cfg, features, learner, diag, s = setup(info)
    r2 = diag._probes(s, 1, CAPACITY)
    assert {k.rsplit("/", 1)[0] for k in r2} == {
        f"{n}/{l}" for n in ("actor", "critic") for l in ("input", "Dense_0", "ResidualBlock_0", "LayerNorm_0")
    }
    assert all(np.isfinite(v).all() for v in r2.values())
    teach = diag._teach(s, 1, CAPACITY)
    seen = {k.rsplit("/", 1)[1] for k in teach if "q_change" in k}
    columns = set(features.inputs(info)[1])
    assert seen == {n for n, (i, j) in features.channels.items() if set(range(i, j)) <= columns}
    assert "teaching/action_change/rssi_history" in teach
    assert all(np.isfinite(v).all() for v in teach.values())
    shares = diag._shares(s, CAPACITY)
    end, r = np.asarray(s.replay["terminated"]) > 0, np.asarray(s.replay["reward"])
    np.testing.assert_allclose(shares["data/share_collision"], (end & (r < 0)).mean(1))
    assert np.asarray(diag.visits(s, 40)).sum() == 80


def test_teaching_in_chunks_equals_one_pass(monkeypatch):
    results = []
    for chunk in (1_024, 24):  # the pool of 64 in one pass; then in 24 + 24 + 16
        monkeypatch.setattr(diagnostics, "TEACHING_CHUNK", chunk)
        cfg, features, learner, diag, s = setup("privileged_obs")
        results.append(diag._teach(s, 1, CAPACITY))
    assert set(results[0]) == set(results[1])
    for key, value in results[0].items():
        np.testing.assert_allclose(results[1][key], value, rtol=1e-4, atol=1e-6, err_msg=key)


# ---------------------------------------------------------------- episodes


def records(length, end, rssi, **columns):
    rows = np.zeros((length, len(COL)), np.float32)
    rows[:, COL["rssi"]] = rows[:, COL["rssi_true"]] = rssi
    rows[:, COL["x"]] = 0.1 * np.arange(length)
    rows[:, COL["t"]] = np.arange(length) + 1
    rows[-1, COL[end]] = 1
    for name, value in columns.items():
        rows[:, COL[name]] = value
    return rows


def test_episode_table():
    cfg, *_ = make()
    ok, bad = -60.0, -90.0
    first = records(10, "success", [ok, bad, bad, ok, bad, ok, ok, ok, ok, ok], r_progress=0.1, layout=1)
    second = records(6, "collision", [bad, ok, ok, bad, bad, bad], r_outage=-0.03)
    other = records(16, "timeout", ok)
    stream = np.stack([np.concatenate([first, second]), other], 1)
    goal_rssi = np.array([[[bad]], [[ok]]])
    split = episodes.EpisodeSplitter(2)
    tables = []
    for a, b in ((0, 3), (3, 12), (12, 16)):  # the cut points must not matter
        rows, starts, rovers = split.add(stream[a:b])
        tables.append(episodes.episode_table(rows, starts, cfg.task, goal_rssi))
    t = episodes.join(tables)
    assert t["length"].tolist() == [10, 6, 16]
    assert t["success"].tolist() == [1, 0, 0] and t["timeout"].tolist() == [0, 0, 1]
    np.testing.assert_allclose(t["outage_time"], [0.6, 0.8, 0])
    assert t["outage_entries"].tolist() == [2, 2, 0] and t["outage_recoveries"].tolist() == [2, 1, 0]
    np.testing.assert_allclose(t["longest_silence"], [0.4, 0.6, 0])
    np.testing.assert_allclose(t["path_length"], [0.9, 0.5, 1.5], atol=1e-6)
    np.testing.assert_allclose(t["path_efficiency"], [1.0 / 0.9, np.nan, np.nan], atol=1e-6)
    assert t["goal_in_dead_zone"].tolist() == [False, True, True]
    out = episodes.summarize(t, cfg.task, "eval")
    assert out["eval/avg_success"] == pytest.approx(1 / 3) and out["eval/avg_length"] == pytest.approx(32 / 3)
    assert out["eval/connected_success_0s"] == 0 and out["eval/connected_success_1s"] == pytest.approx(1 / 3)
    assert out["eval/goal_dead/success"] == 0 and out["eval/goal_live/success"] == 1
    assert (
        episodes.summarize(episodes.episode_table(*split.add(stream[:0])[:2], cfg.task, goal_rssi), cfg.task, "eval")
        == {}
    )
