"""CPU checks for Experiment 3 Pilot 4, on the small saved state of the Pilot 3 tests."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.exp12 import exp3_pilot3_load as load
from experiments.exp12 import exp3_pilot3_tests as pilot3
from experiments.exp12 import exp3_pilot4_explore as explore
from experiments.exp12 import exp3_pilot4_gates as gates
from experiments.exp12 import exp3_pilot4_refit as refit
from experiments.exp12 import exp3_pilot4_run as run
from experiments.exp12 import exp3_pilot4_swap as swap
from experiments.exp12 import exp3_pilot4_trace as trace
from experiments.exp12.online_exp2_pilot import _hash, frozen_normalizer
from scale_rl.agents.sac.sac_network import SACCritic
from tests.test_exp3_pilot3 import STEPS, TINY, write_parent

BUDGET = pilot3.Budget(
    episodes=2,
    updates=4,
    saves=(2, 4),
    main_update=2,
    batch_size=8,
    slope_samples=4,
    chunk=2,
    evaluation_episodes=2,
)


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """The Pilot 3 parent, plus the files of its last official diagnostic."""
    root = tmp_path_factory.mktemp("exp2") / "humanoid-run_seed3_reference_small"
    with patch.object(load, "ARCHITECTURES", TINY):
        runner = write_parent(root)
        directory = root / "official" / "raw_01000000"
        directory.mkdir(parents=True)
        data = runner.trainer.buffer
        np.savez_compressed(
            directory / "heldout.npz",
            observation=data._observations[:64],
            action=data._actions[:64],
            reward=data._rewards[:64],
            terminated=data._terminateds[:64],
            next_observation=data._next_observations[:64],
        )
        sac = runner.trainer._sac_agent
        reference = {
            "actor": _hash(sac.actor),
            "temperature": _hash(sac.temperature),
            "normalizer": frozen_normalizer(runner.trainer.agent)[1],
        }
        digest = hashlib.sha256((directory / "heldout.npz").read_bytes()).hexdigest()
        (directory / "metrics.json").write_text(
            json.dumps({"heldout_sha256": digest, "state": {"reference": reference}})
        )
        yield root, runner


@pytest.fixture(scope="module")
def parent(saved):
    return load.load_parent(saved[0], saved[1].source_commit)


def equal(a, b):
    jax.tree.map(np.testing.assert_array_equal, a, b)


def test_loader_adds_the_active_critic_and_the_whole_replay(saved, parent):
    buffer = saved[1].trainer.buffer
    equal(parent.reference_critic.params, saved[1].trainer._sac_agent.critic.params)
    for name, values in parent.replay.items():
        np.testing.assert_array_equal(values, getattr(buffer, "_" + name)[:STEPS])


def test_generic_share_of_known_slopes():
    rng = np.random.default_rng(0)
    common = rng.normal(size=6)
    varying = rng.normal(size=(20000, 6))
    varying -= varying.mean(0)
    assert swap.generic_share(np.tile(common, (50, 1))) == pytest.approx(1)
    assert swap.generic_share(varying) == pytest.approx(0, abs=1e-4)
    g = common + varying
    shared = (common**2).sum()
    expected = shared / (shared + (varying**2).sum(1).mean())
    assert swap.generic_share(g) == pytest.approx(expected, abs=1e-3)


def test_slopes_of_a_quadratic_critic(parent):
    """q = w(s)·a has slope w(s) wherever the actor acts."""
    obs = swap.fixed_states(parent, 16)
    dim = parent.replay["actions"].shape[1]

    def weights(observations):
        return jnp.arange(dim) + observations[:, :1]

    critic = jax.tree_util.Partial(
        lambda observations, actions: (weights(observations) * actions).sum(-1)
    )
    slopes = swap.slopes_at_parent(
        parent.actor, critic, obs, jax.random.PRNGKey(0), samples=4
    )
    np.testing.assert_allclose(slopes, weights(obs), rtol=1e-5)


def test_planted_arms_have_the_planned_dose():
    rng = np.random.default_rng(0)
    slopes = {name: rng.normal(0.3, 1, (4000, 5)) for name in ("small", "large")}
    averages, scales = swap.constants(slopes)
    energy = (slopes["small"] ** 2).sum(1).mean()
    for arm, expected in ((10, 0.5), (11, 1.0)):
        g = np.broadcast_to(
            swap.line_slope(arm, slopes, averages, scales), slopes["small"].shape
        )
        assert (g**2).sum(1).mean() == pytest.approx(energy)
        assert swap.generic_share(g) == pytest.approx(expected, abs=1e-3)
    np.testing.assert_allclose(
        swap.line_slope(5, slopes, averages, scales),
        slopes["small"] - averages["small"] + averages["large"],
    )
    np.testing.assert_allclose(
        swap.line_slope(9, slopes, averages, scales),
        slopes["large"] - averages["large"],
    )


def test_whole_and_line_brake_arms_reproduce_pilot_3(parent):
    critics = {**parent.critics, "reference": parent.reference_critic}
    slopes, _ = swap.measure(parent, critics, BUDGET, states=32)
    actors = swap.train_swaps(parent, critics, slopes, BUDGET)
    spread = {"small": 1.0, "large": 1.0}
    before = pilot3.train_arms(parent, spread, BUDGET)[0][BUDGET.main_update]
    for arm in (1, 2, 3, 4):
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7),
            actors[arm].params,
            before[arm].params,
        )


def test_refit_critics_see_the_same_batches(parent):
    shapes = {"a": (1, 8, None, 1), "b": (1, 8, None, 1), "c": (1, 8, None, 3)}
    critics, _ = refit.refit(parent, shapes, updates=5, batch_size=8, chunk=2)
    equal(critics["a"].params, critics["b"].params)
    assert any(
        not np.array_equal(x, y)
        for x, y in zip(
            jax.tree.leaves(critics["a"].params), jax.tree.leaves(critics["c"].params)
        )
    )


@pytest.mark.parametrize("mode", ["gate", "add"])
def test_action_path_with_zero_weights_is_the_normal_critic(mode):
    obs, actions = (
        jax.random.normal(jax.random.PRNGKey(i), (4, n))
        for i, n in ((0, 5), (1, 3))
    )
    plain = SACCritic("residual", 2, 8, jnp.float32)
    params = plain.init(jax.random.PRNGKey(2), obs, actions)["params"]
    path = refit.ActionPathCritic(2, 8, mode)
    other = path.init(jax.random.PRNGKey(3), obs, actions)["params"]
    encoder = params["encoder"]
    other = dict(other)
    other["Dense_0"] = encoder["Dense_0"]
    other["final_norm"] = encoder["LayerNorm_0"]
    other["predictor"] = params["predictor"]
    for i in range(2):
        other[f"ResidualBlock_{i}"] = encoder[f"ResidualBlock_{i}"]
        other[f"action_{i}"] = jax.tree.map(jnp.zeros_like, other[f"action_{i}"])
    np.testing.assert_allclose(
        path.apply({"params": other}, obs, actions),
        plain.apply({"params": params}, obs, actions),
        rtol=1e-6,
    )


def made_up(arms, **changes):
    """24 parents with chosen arm returns and measures."""
    rows = []
    for environment in gates.ENVIRONMENTS:
        for seed in (3, 4, 5):
            for reference in ("reference_small", "reference_large"):
                rows.append(
                    {
                        "environment": environment,
                        "seed": seed,
                        "reference_regime": reference,
                        "arms": {str(k): v for k, v in arms.items()},
                        "generic": {"small": 0.2, "large": 0.4},
                        "planted": {"10": 0.5, "11": 1.0},
                        "arm0_drift": 0.0,
                        "pilot3_drift": None,
                        **changes,
                    }
                )
    return rows


def additive(specific, generic, brakes):
    """Arm returns when each large part costs a fixed amount."""
    parts = {1: (), 2: (0, 1, 2), 3: (0, 1), 4: (2,), 5: (1,), 6: (0,)}
    parts |= {7: (1, 2), 8: (0, 2)}
    cost = specific, generic, brakes
    arms = {k: 100.0 - sum(cost[i] for i in v) for k, v in parts.items()}
    return arms | {0: 100.0, 9: arms[2] + 0.75 * generic, 10: 80.0, 11: 60.0}


def test_three_shares_sum_to_the_whole_gap_and_decide():
    report = gates.gate_a(made_up(additive(5, 20, 15)))
    shares = [report["values"][k]["share"] for k in gates.SHAPLEY]
    assert shares == pytest.approx([5 / 40, 20 / 40, 15 / 40])
    assert report["decision"] == "PASS"
    assert gates.gate_a(made_up(additive(20, 1, 19)))["decision"] == "KILL"
    small_gap = gates.gate_a(made_up(additive(0.5, 1, 1)))
    assert small_gap["decision"] == "UNUSABLE"
    drifted = gates.gate_a(made_up(additive(5, 20, 15), arm0_drift=0.2))
    assert drifted["failed_validity"] == ["arm0_matches_screen"]
    with pytest.raises(ValueError, match="all 12 units"):
        gates.gate_a(made_up(additive(5, 20, 15))[:-1])


def refit_rows(returns, generic):
    rows = made_up({})
    for row in rows:
        row |= {"returns": returns, "generic": generic}
        row["td"] = {"L": 1.0, "L_gate": 1.0}
    return rows


def test_shape_and_repair_rules():
    returns = {"S": 100, "S2": 100, "L": 60, "L2": 60, "D": 62, "W": 98}
    assert gates.gate_b(refit_rows(returns, {}))["decision"] == "DEPTH"
    returns |= {"D": 80, "W": 80}
    assert gates.gate_b(refit_rows(returns, {}))["decision"] == "BOTH"
    returns = {"S": 100, "L": 60, "L_gate": 90, "L_add": 65, "S_gate": 101}
    generic = {"S": 0.2, "L": 0.4, "L_gate": 0.25}
    assert gates.gate_c(refit_rows(returns, generic))["decision"] == "PASS"
    returns |= {"L_gate": 62}
    assert gates.gate_c(refit_rows(returns, generic))["decision"] == "KILL"


def write_results(root, returns, skip=()):
    """Result files of one stage a parent per name, with random = 10 and parent = 110."""
    for row in made_up({}):
        name = explore.folder(row)
        if row["environment"] not in explore.GROUPS["locomotion"] or name in skip:
            continue
        common = {
            "identity": {k: row[k] for k in ("environment", "seed", "reference_regime")},
            "provenance": {},
            "source": {},
            "budget": {},
            "runtime": {"device": "gpu", "cpu": "cpu", "jax": "0"},
        }
        results = {
            "screen": {"returns": {"parent_noisy": [110.0], "random": [10.0]}},
            "a": {
                "returns": {str(k): {"noisy": [v, v + 2]} for k, v in returns.items()},
                "critics": {},
                "planted_share": {},
            },
            "b": {
                "returns": {f"arm{k}_noisy": [v, v + 1] for k, v in returns.items()}
            },
        }
        (root / name).mkdir(parents=True)
        for stage, result in results.items():
            (root / name / f"{stage}.json").write_text(
                json.dumps({**common, "result": result})
            )


def test_exploratory_readout_reads_a_subset_and_never_decides(tmp_path):
    write_results(
        tmp_path, additive(5, 20, 15), skip=["dog-run_seed3_reference_small"]
    )
    report = explore.explore(tmp_path, "a", tmp_path)
    assert report["label"].startswith("EXPLORATORY") and "decision" not in report
    assert report["dropped_units"] == ["dog-run_seed3"]
    assert set(report["groups"]) == {"dog-run", "humanoid-run", "locomotion", "all"}
    group = report["groups"]["locomotion"]
    assert group["units"] == 5 and group["mean_gap"] == pytest.approx(0.4)
    assert group["mean_score"]["1"] == pytest.approx((101 - 10) / 100)
    shares = [group["share_of_gap"][k]["share"] for k in gates.SHAPLEY]
    assert shares == pytest.approx([5 / 40, 20 / 40, 15 / 40])
    check = report["pilot3_check"]["dog-run_seed4_reference_small"]["arm0"]
    assert check["identical_episodes"] == 0.5
    assert check["drift_in_standard_errors"] == pytest.approx(1)
    json.dumps(report, allow_nan=False)


def test_all_stages_run_and_the_gate_reader_reads_them(saved, tmp_path, monkeypatch):
    root, runner = saved
    shapes = dict.fromkeys(refit.STAGE_B) | dict.fromkeys(refit.STAGE_C)
    for name, (_, _, mode, stream) in (refit.STAGE_B | refit.STAGE_C).items():
        shapes[name] = 1, 8, mode, stream
    monkeypatch.setattr(run, "code_commit", lambda: "pin")
    monkeypatch.setattr(run, "STAGE_B", {k: shapes[k] for k in refit.STAGE_B})
    monkeypatch.setattr(run, "STAGE_C", {k: shapes[k] for k in refit.STAGE_C})
    screen = run.screen
    monkeypatch.setattr(
        run, "screen", lambda *a: {**screen(*a), "usable": True}
    )
    copy = tmp_path / root.name
    shutil.copytree(root, copy)
    results = tmp_path / "results"
    with patch.object(load, "ARCHITECTURES", TINY):
        for stage in run.STAGES:
            run.main(
                [
                    f"--stage={stage}",
                    f"--run-dir={copy}",
                    f"--exp2-commit={runner.source_commit}",
                    f"--results={results}",
                    "--workers=1",
                ],
                budget=BUDGET,
                updates=3,
                states=16,
            )
    for stage in ("a", "b", "c"):
        (row,) = gates.read_rows(results, stage)
        assert row["environment"] == "humanoid-run"
        screen = gates._load(results / copy.name, "screen")["result"]["returns"]
        assert explore.scores(row, screen)["0"] == pytest.approx(1)
    assert row["returns"].keys() >= {"0", "S", "L", "L_gate", "L_add", "S_gate"}
    assert (results / copy.name / "critics_c.msgpack").is_file()

    # The trace reuses the saved critics and ends on stage B's own actors.
    monkeypatch.setattr(trace, "STAGE_B", run.STAGE_B)
    monkeypatch.setattr(trace, "code_commit", lambda: "pin")
    arguments = [
        f"--run-dir={copy}",
        f"--exp2-commit={runner.source_commit}",
        f"--results={results}",
        f"--out={tmp_path / 'trace'}",
        "--workers=1",
    ]
    with patch.object(load, "ARCHITECTURES", TINY):
        trace.main(arguments, budget=BUDGET, stops=(0, 2), states=16)
    record = json.loads((tmp_path / "trace" / f"trace_{copy.name}.json").read_text())
    stops = record["result"]["stops"]
    for name in trace.NAMES:
        assert set(stops["0"][name]["q_gain"].values()) == {0.0}
        assert stops["0"][name]["return"] == record["result"]["parent_return"]
        assert record["result"]["drift_from_stage_b"][name] == pytest.approx(0, abs=1e-6)
    assert any(stops["2"]["S"]["q_gain"].values())


def test_pool_releases_stage_c_only_after_b_and_a_surviving_stage_a(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from exp3_pilot4_pool import Pool4

    name = "dog-run_seed3_reference_small"
    pool = Pool4(
        argparse.Namespace(
            stage=None,
            parents=[name],
            results=tmp_path,
            exp2_results=tmp_path / "exp2",
            source_commit="pin",
            exp2_commit="exp2",
        )
    )
    (pool.output / name).mkdir(parents=True)

    def finish(stage, **result):
        record = {
            "source": {"pilot_commit": "pin", "exp2_commit": "exp2"},
            "result": result,
        }
        (pool.output / name / f"{stage}.json").write_text(json.dumps(record))

    decide = lambda value: (pool.output / "decision_stage_a.json").write_text(
        json.dumps({"decision": value})
    )
    assert not pool.released(name, "a")
    finish("screen", usable=True)
    assert pool.released(name, "a") and pool.released(name, "b")
    finish("b")
    assert not pool.released(name, "c")
    decide("KILL")
    assert not pool.released(name, "c")
    decide("MIXED")
    assert pool.released(name, "c")
    decide("UNUSABLE")
    assert not pool.released(name, "c")
    monkeypatch.setenv("EXP3_C_ON_UNUSABLE_A", "1")
    assert pool.released(name, "c")
    decide("KILL")
    assert not pool.released(name, "c")
