"""CPU checks for the opt-in official Exp2 protocol (exp2-official-v1)."""

import contextlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from omegaconf import OmegaConf

from experiments.exp1 import compose_config
from experiments.exp12 import official_exp2 as official
from experiments.exp12.heldout_td import td_residuals
from experiments.exp12.official_exp2_queue import (ENVIRONMENT_ORDER, claim_next, identities, run_name,
                                                   schedule, try_claim)
from experiments.exp12.online_exp2_pilot import _replay_hash
from experiments.exp12.state import latest_state_dir
from experiments.online_exp2 import validate
from scripts.check_exp12_campaign_inventory import budget as exp1_budget
from tests.test_revised_exp2_runner import revised_cfg, wrapped_branch_env, wrapped_env

CONFIGS = str(Path(__file__).resolve().parents[1] / "configs")


def official_cfg():
    value = revised_cfg()
    OmegaConf.set_struct(value, False)
    value.project_name = "official experiment two primary held out"
    value.online_exp2.update({"protocol": "exp2-official-v1", "probe_checkpoints": [],
                              "supplementary_project": "official experiment 2 supplementary overfit",
                              "validation_every": 2, "heldout_raw_steps": 6})
    return value


def patches():
    stack = contextlib.ExitStack()
    stack.enter_context(patch("experiments.online_exp2.validate", return_value=(4, [4, 8], [])))
    stack.enter_context(patch("experiments.exp12.online_exp2_diagnostic.reference_roles",
                              return_value=((1, 8), (1, 8), (1, 8))))
    stack.enter_context(patch("experiments.exp12.trainer.create_envs",
                              lambda **kwargs: (wrapped_env(), wrapped_env())))
    for target in ("online_exp2_pilot", "official_exp2", "heldout_data"):
        stack.enter_context(patch(f"experiments.exp12.{target}._branch_env", wrapped_branch_env))
    return stack


class OfficialConfigTest(unittest.TestCase):
    def test_official_schedule_and_learning_arms(self):
        for regime in ("small", "large"):
            cfg = official.compose_official_config(
                {"environment": "dog-run", "seed": 3, "reference_regime": "reference_" + regime})
            steps, checks, probes = validate(cfg)
            self.assertEqual(checks, [50000 * i for i in range(1, 21)])
            self.assertEqual(probes, [])
            self.assertEqual(list(cfg.online_exp2.measurement_raw_steps), [0, 2500, 5000])
            cfg.online_exp2.checkpoint_raw_steps = [(i * 1000000 + 7) // 15 for i in range(1, 16)]
            with self.assertRaises(ValueError):
                validate(cfg)
        self.assertEqual(official.OfficialExp2.conditions, (("small", "learning"), ("large", "learning")))
        pilot = compose_config(CONFIGS, "online_exp2_pilot_reference_small", [], allow_pilot=True)
        self.assertEqual(len(validate(pilot)[1]), 15)

    def test_per_environment_exp1_budgets(self):
        self.assertEqual(len(ENVIRONMENT_ORDER), 10)
        for env in ENVIRONMENT_ORDER:
            raw = exp1_budget(env)
            self.assertEqual(raw, 500_000 if env in ("swimmer-swimmer15", "hopper-hop") else 1_000_000)
            cfg = official.compose_official_config({"environment": env, "seed": 1,
                                                    "reference_regime": "reference_small"})
            steps, checks, _ = validate(cfg)
            p = cfg.online_exp2
            self.assertEqual(checks, [raw // 20 * i for i in range(1, 21)])
            self.assertEqual(checks[-1], raw)
            self.assertEqual(steps, raw // 2)
            self.assertEqual((int(p.reference_raw_steps), int(p.training_interactions)), (raw, raw // 2))
            self.assertEqual(list(p.checkpoint_steps), [raw // 40 * i for i in range(1, 21)])
            self.assertEqual(schedule(env)["checkpoint_raw_steps"], checks)
            for field, wrong in (("reference_raw_steps", 2 * raw), ("training_interactions", raw),
                                 ("checkpoint_steps", [c // 4 for c in checks])):
                bad = official.compose_official_config({"environment": env, "seed": 1,
                                                        "reference_regime": "reference_small"})
                bad.online_exp2[field] = wrong
                with self.assertRaises(ValueError):
                    validate(bad)

    def test_single_critic_td_residual(self):
        for env in ("dog-run", "myo-key-turn"):
            cfg = official.compose_official_config({"environment": env, "seed": 1,
                                                    "reference_regime": "reference_large"})
            self.assertFalse(cfg.env.episodic)
            self.assertFalse(cfg.agent.critic_use_cdq)
            trainer = SimpleNamespace(cfg=cfg, _sac_agent=SimpleNamespace(actor=None, temperature=None))
            self.assertIs(official.OfficialExp2._td_args(None, trainer)[3], False)

    def test_mc_returns_bootstrap_only_on_truncation(self):
        g = 0.5
        reward = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        term = np.array([False, True, False, False, False])
        trunc = np.array([False, False, False, True, False])
        boot = np.array([9.0, 7.0, 9.0, 4.0, 2.0])  # used only at index 3 (truncated) and 4 (rollout end)
        returns = official.mc_returns(reward, term, trunc, boot, g)
        np.testing.assert_allclose(returns, [1 + g, 1, 1 + g * (1 + g * 4), 1 + g * 4, 1 + g * 2])
        self.assertTrue(np.all(np.isfinite(returns)))

    def test_nmse_nan_on_constant_returns(self):
        with self.assertLogs(official.__name__, "WARNING"):
            self.assertTrue(np.isnan(official.normalized_mse(1.0, np.full(5, 3.0))))
        self.assertEqual(official.normalized_mse(2.0, np.array([0.0, 2.0])), 2.0)

    def test_gap_math(self):
        self.assertEqual(official.gaps({"D": 2.0, "V": 4.0, "H": 12.0}), {"gap1": 2.0, "gap2": 3.0})


class OfficialQueueTest(unittest.TestCase):
    def test_run_list_order(self):
        rows = identities()
        self.assertEqual(len(rows), 200)
        self.assertEqual(len({run_name(r) for r in rows}), 200)
        blocks = [r["environment"] for r in rows]
        self.assertEqual([blocks[i * 20] for i in range(10)], list(ENVIRONMENT_ORDER))
        for i, env in enumerate(ENVIRONMENT_ORDER):
            self.assertEqual(set(blocks[i * 20:(i + 1) * 20]), {env})
        self.assertEqual(rows[:2], [{"environment": "dog-run", "seed": 1, "reference_regime": "reference_small"},
                                    {"environment": "dog-run", "seed": 1, "reference_regime": "reference_large"}])
        self.assertEqual(len(identities(8)), 160)

    def test_queue_never_skips_a_block(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory) / run_name(r) for r in identities(2)]
            done = set()
            complete = lambda root: root in done
            held = []
            for expected in roots[:20]:
                root, lock = claim_next(roots, complete)
                self.assertEqual(root, expected)
                held.append(lock)
            self.assertEqual(claim_next(roots, complete)[0], roots[20])
            held[3].close()  # a block-1 worker died: its run is claimed again before block 2 continues
            root, lock = claim_next(roots, complete)
            self.assertEqual(root, roots[3])
            done.update(roots[:20])
            self.assertIsNone(claim_next(roots[:20], complete))
            for value in held + [lock]:
                value.close()


class OfficialWorkerTest(unittest.TestCase):
    def run_worker(self, roots, outcomes, slice_id="job1"):
        """outcomes maps run name to a list of exit codes; 0 writes analysis.json."""
        from experiments.exp12 import official_exp2_queue as queue

        calls = []

        def launch(root):
            calls.append(root.name)
            code = outcomes[root.name].pop(0) if outcomes.get(root.name) else 0
            if code == 0:
                (root / "analysis.json").write_text("{}")
            return code

        with contextlib.redirect_stdout(__import__("io").StringIO()) as out:
            code = queue.work(roots, launch, slice_id)
        return code, calls, out.getvalue()

    def test_failures_never_stop_the_worker_and_skip_after_three(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory) / name for name in ("a", "b", "c")]
            code, calls, out = self.run_worker(roots, {"a": [1, 1, 1, 1], "b": [2]})
            self.assertEqual(code, 0)
            self.assertEqual(calls, ["a", "a", "a", "b", "b", "c"])
            self.assertIn("SKIPPED a", out)
            self.assertEqual(out.count("FAILED"), 4)
            self.assertTrue(out.rstrip().endswith("NO_UNCLAIMED_WORK"))
            self.assertFalse((roots[0] / "analysis.json").exists())
            # A later slice retries the skipped run; its state is never deleted.
            code, calls, _ = self.run_worker(roots, {}, slice_id="job2")
            self.assertEqual(calls, ["a"])

    def test_free_worker_picks_up_leftover_runs(self):
        from experiments.exp12.official_exp2_queue import try_claim

        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory) / name for name in ("a", "b", "c")]
            for root in roots:
                root.mkdir()
            held = try_claim(roots[0] / ".claim.lock")  # another worker owns run a
            _, calls, _ = self.run_worker(roots, {})
            self.assertEqual(calls, ["b", "c"])
            held.close()  # that worker died; a free worker resumes its leftover run
            _, calls, out = self.run_worker(roots, {})
            self.assertEqual(calls, ["a"])
            self.assertIn("NO_UNCLAIMED_WORK", out)


class OfficialRunTest(unittest.TestCase):
    def test_source_mismatch_resume_after_nmse_halt(self):
        import wandb

        def strict_nmse(mse, returns):  # pre-fix behavior: halt at checkpoint 8 (calls 3+)
            calls.append(1)
            if halt and len(calls) > 2:
                raise ValueError("nonfinite official diagnostic")
            return 1.0

        def new_source(runner):
            runner.source_commit, runner.source_hash = "f" * 40, "fixed-source"
            return runner

        cfg = lambda: (lambda c: (setattr(c, "seed", int(c.seed) + 2), c)[1])(official_cfg())
        with tempfile.TemporaryDirectory() as directory, patches(), patch.dict(
                os.environ, {"WANDB_MODE": "offline", "WANDB_DIR": directory}):
            calls, halt = [], False
            with patch("experiments.exp12.official_exp2.normalized_mse", strict_nmse):
                reference = official.OfficialExp2(cfg(), str(Path(directory) / "reference"))
                reference.run()
            wandb.teardown()
            root = Path(directory) / "run"
            calls, halt = [], True
            first = official.OfficialExp2(cfg(), str(root))
            saved = (first.source_commit, first.source_hash)
            with patch("experiments.exp12.official_exp2.normalized_mse", strict_nmse), \
                    self.assertRaises(ValueError):
                first.run()
            wandb.teardown()
            self.assertFalse((root / "official/raw_00000008/metrics.json").exists())

            with self.assertRaisesRegex(ValueError, "checkpoint identity mismatch"):
                new_source(official.OfficialExp2(cfg(), str(root))).run()
            wandb.teardown()
            with patch.dict(os.environ, {"EXP2_ALLOW_SOURCE_MISMATCH_RESUME": "0" * 40}), \
                    self.assertRaisesRegex(ValueError, "checkpoint identity mismatch"):
                new_source(official.OfficialExp2(cfg(), str(root))).run()
            wandb.teardown()

            with patch.dict(os.environ, {"EXP2_ALLOW_SOURCE_MISMATCH_RESUME": saved[0]}):
                resumed = new_source(official.OfficialExp2(cfg(), str(root)))
                resumed.run()
            self.assertTrue((root / "analysis.json").is_file())
            history = json.loads((root / "source_history.json").read_text())
            self.assertEqual([(h["source_commit"], h["source_sha256"]) for h in history],
                             [saved, ("f" * 40, "fixed-source")])
            self.assertEqual(history[1]["checkpoint"], 4)
            row = [r for r in resumed.rows if r["type"] == "source_mismatch_resume"]
            self.assertEqual(len(row), 1)
            self.assertEqual(resumed.trainer.logger.run_id, reference.wandb_ids["primary"])
            # Same training trajectory as the uninterrupted run.
            states = [json.loads((r / "official/raw_00000008/metrics.json").read_text())["state"]
                      for r in (Path(directory) / "reference", root)]
            self.assertEqual(states[0]["reference"], states[1]["reference"])
            self.assertEqual(states[0]["shadows"], states[1]["shadows"])
            # V by content: _replay_hash pickles the pending n-step deque, whose bytes can differ after restore.
            for k, v in official._buffer_arrays(reference.validation).items():
                np.testing.assert_array_equal(v, official._buffer_arrays(resumed.validation)[k])

    def test_constant_returns_log_nan_nmse_and_run_continues(self):
        with tempfile.TemporaryDirectory() as directory, patches(), patch.dict(
                os.environ, {"WANDB_MODE": "offline", "WANDB_DIR": directory}), patch(
                "experiments.exp12.official_exp2.mc_returns", lambda reward, *a: np.full(len(reward), 2.0)):
            root = Path(directory) / "run"
            cfg = official_cfg()
            cfg.seed = int(cfg.seed) + 1  # own W&B ids: the smoke test reuses the default identity in-process
            runner = official.OfficialExp2(cfg, str(root))
            runner.run()
            rows = [r for r in runner.rows if r["type"] == "official_diagnostic"]
            self.assertEqual([r["checkpoint"] for r in rows], [4, 8])
            for row in rows:
                self.assertIsNone(row["supplementary/mc/small/nmse"])
                self.assertTrue(np.isfinite(row["supplementary/mc/small/mse"]))
            with np.load(root / "official/raw_00000008/diagnostics.npz") as data:
                self.assertTrue(np.isnan(data["mc_nmse_large"]))
            record = json.loads((root / "official/raw_00000008/metrics.json").read_text())
            self.assertTrue(np.isnan(record["supplementary"]["supplementary/mc/large/nmse"]))
            runner.trainer.close()
            __import__("wandb").teardown()  # W&B caches WANDB_DIR per process; reset it for the next test

    def test_smoke_resume_and_read_only_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory, patches(), patch.dict(
                os.environ, {"WANDB_MODE": "offline", "WANDB_DIR": directory}):
            root = Path(directory) / "run"
            runner = official.OfficialExp2(official_cfg(), str(root))
            runner.run()
            trainer = runner.trainer
            self.assertEqual(trainer.raw_env_steps, 8)
            # H and V never enter the training replay; V only ever grows by its own steps.
            self.assertEqual(len(trainer.buffer), trainer.interaction_step)
            self.assertEqual(len(runner.validation), trainer.interaction_step // 2)
            self.assertIsNot(runner.validation, trainer.buffer)
            rows = [r for r in runner.rows if r["type"] == "official_diagnostic"]
            self.assertEqual([r["checkpoint"] for r in rows], [4, 8])
            for key in ("heldout/small_test_td_mse", "heldout/gradient_cosine",
                        "supplementary/own/large/gap1", "supplementary/common/small/gap2",
                        "supplementary/common/large/td_H", "supplementary/mc/small/mse",
                        "supplementary/mc/small/nmse", "supplementary/mc/large/mse",
                        "supplementary/mc/large/nmse"):
                self.assertIn(key, rows[0])
                self.assertTrue(np.isfinite(rows[0][key]))
            self.assertEqual(set(runner._pilot_analysis()["conditions"]), {"small_learning", "large_learning"})
            self.assertFalse(any(r["type"] == "probe" for r in runner.rows))
            self.assertFalse(list(root.glob("diagnostics/*/small_frozen.pkl")))
            offline = " ".join(p.name for p in Path(directory).glob("wandb/offline-run-*"))
            for run_id in runner.wandb_ids.values():
                self.assertIn(run_id, offline)

            again = official.OfficialExp2(official_cfg(), str(root))
            again.restore(latest_state_dir(root / "state"))
            self.assertEqual(_replay_hash(again.validation), _replay_hash(runner.validation))
            np.testing.assert_array_equal(again.validation_key, runner.validation_key)
            self.assertEqual(again.trainer.logger.run_id, runner.wandb_ids["primary"])
            self.assertEqual(json.dumps(again._state_hashes(again.trainer), sort_keys=True),
                             json.dumps(runner._state_hashes(trainer), sort_keys=True))

            # Supplementary invariance and one common target for both critics.
            with np.load(root / "official/raw_00000008/heldout.npz") as data:
                heldout = {k: np.asarray(data[k]) for k in official.BUFFER_FIELDS}
            targets = []

            def spy(actor, temperature, critics, *args):
                targets.append({n: c.target for n, c in critics.items()})
                return td_residuals(actor, temperature, critics, *args)

            before = again._state_hashes(again.trainer)
            with patch("experiments.exp12.official_exp2.td_residuals", spy):
                metrics = again._supplementary_metrics(again.trainer, heldout, 8)
            again._heldout_metrics(again.trainer, official._load_heldout(
                root / "official/raw_00000008/heldout.npz"), 8)
            self.assertEqual(again._state_hashes(again.trainer), before)
            reference = again.trainer._sac_agent._target_critic
            common = targets[3:]
            self.assertEqual(len(common), 3)
            for entry in common:
                self.assertIs(entry["small"], reference)
                self.assertIs(entry["large"], reference)
            self.assertEqual(metrics["supplementary/own/small/gap1"],
                             metrics["supplementary/own/small/td_V"] / metrics["supplementary/own/small/td_D"])
            # Ported pilot metrics and per-checkpoint arrays.
            with np.load(root / "official/raw_00000008/diagnostics.npz", allow_pickle=False) as data:
                for name in ("small", "large"):
                    for key in ("_train_td_residual", "_heldout_td_residual", "_gradient", "_parameter_delta"):
                        self.assertIn(name + key, data.files)
                    self.assertIn("prediction_" + name, data.files)
                for key in ("mc_return", "mc_bootstrap"):
                    self.assertIn(key, data.files)
                for key in ("indices", "train_indices", "reward_to_go", "complete", "metrics_json",
                            "checkpoint", "checkpoint_identity", "dataset_sha256"):
                    self.assertIn(key, data.files)
            heldout = official._load_heldout(root / "official/raw_00000008/heldout.npz")
            heldout["complete"] = np.ones_like(heldout["complete"])
            primary, _ = again._heldout_metrics(again.trainer, heldout, 8)
            for name in ("small", "large"):
                for key in ("train_td_mse", "test_td_mse", "gradient_norm", "delta_norm",
                            "reward_return_mse_complete"):
                    self.assertIn(f"heldout/{name}_{key}", primary)

            # Resuming a finished checkpoint never re-logs to W&B.
            with patch("wandb.run", MagicMock()), patch("wandb.log") as log, \
                    patch.object(again, "_log_supplementary") as supplementary, \
                    patch("experiments.online_exp2.OnlineExp2._checkpoint"):
                again._checkpoint(again.trainer)
            log.assert_not_called()
            supplementary.assert_not_called()
            again.trainer.close()


if __name__ == "__main__":
    unittest.main()
