"""CPU engineering checks with the real SAC models and synthetic environments."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.exp12.exp3_pilot2_journal import BranchJournal
from experiments.exp12.exp3_pilot2_runner import run_parent
from experiments.online_exp2 import OnlineExp2
from tests.test_online_exp2_driver import cfg, tiny_envs, tiny_eval_env


class RunnerTests(unittest.TestCase):
    def test_journal_corruption_and_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            journal = BranchJournal(temp, {"seed": 1})
            journal.save({"counter": 1}, [{"step": 1}])
            journal.save({"counter": 2}, [{"step": 2}])
            self.assertEqual(list(journal.rows()), [{"step": 1}, {"step": 2}])
            self.assertEqual(journal.restore(), {"counter": 2})
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                BranchJournal(temp, {"seed": 2})
            (Path(temp) / (journal.entry["segments"][0] + ".jsonl")).write_text("bad")
            with self.assertRaisesRegex(ValueError, "integrity failure"):
                journal.restore()

    def test_all_branches_and_paired_restart(self):
        with tempfile.TemporaryDirectory() as temp, (
            patch("experiments.exp12.trainer.create_envs", tiny_envs)
        ), patch("experiments.online_exp2.create_eval_env", tiny_eval_env), patch(
            "experiments.exp12.exp3_pilot2_runner._branch_env", lambda *_: tiny_eval_env()
        ), patch("experiments.exp12.exp3_pilot2_runner.FROZEN_GRADIENT_INTERVAL", 2), patch(
            "experiments.exp12.exp3_pilot2_runner.RETURN_MARKERS", (2, 6)
        ):
            config = cfg()
            config.agent.actor_hidden_dim = 8
            config.agent.actor_num_blocks = 1
            config.updates_per_interaction_step = 1
            ref = OnlineExp2(config, str(Path(temp) / "reference"))
            ref.trainer.update_step = 66001
            ref.parent = {"seed": 1, "environment": "fixture"}
            ref.heldout_path = Path(temp) / "heldout.npz"
            ident = dict(parent=ref.parent, protocol="exp2-heldout-v1", raw_steps=5000)
            encoded = json.dumps(ident, sort_keys=True)
            np.savez(ref.heldout_path, observation=np.ones((4, 3), np.float32),
                     identity_sha256=hashlib.sha256(encoded.encode()).hexdigest(), identity_json=encoded)
            ref.heldout_sha = hashlib.sha256(ref.heldout_path.read_bytes()).hexdigest()
            options = dict(wandb_entity=None, horizon=6, save_every=1)
            binding = dict(source_commit="fixture", parent=ref.parent,
                           checkpoint_sha256="fixture", heldout_sha256=ref.heldout_sha)
            def run(root, **kwargs):
                return run_parent(ref, binding, Path(temp) / root, **options, **kwargs)

            self.assertTrue(run("full"))
            target = Path(temp) / "resumed" / "C-small-learning-matched__C-large-learning-matched"
            checkpoints = 0
            def interrupt_matched():
                nonlocal checkpoints
                if target.exists():
                    checkpoints += 1
                return checkpoints == 2

            self.assertFalse(run("resumed", checkpoint_requested=interrupt_matched))
            marker = json.loads((target / "LATEST.json").read_text())
            partial = BranchJournal(target, marker["binding"]).restore()
            self.assertFalse(partial["complete"])
            self.assertEqual([b["raw"] for b in partial["branches"]], [1, 1])
            self.assertTrue(run("resumed"))
            branches = set()
            gradients = 0
            matched = 0
            common = np.load(Path(temp) / "full" / "branch_calibration.npy", allow_pickle=False)
            np.testing.assert_array_equal(common, np.zeros((1, 3), np.float32))
            for group in (Path(temp) / "full").iterdir():
                if not group.is_dir():
                    continue
                def evidence(path):
                    binding = json.loads((path / "LATEST.json").read_text())["binding"]
                    journal = BranchJournal(path, binding)
                    state = journal.restore()
                    self.assertTrue(state["complete"])
                    self.assertTrue(all(b["raw"] == 6 and b["ticks"] == 6 for b in state["branches"]))
                    return list(journal.rows()), state["branches"]

                rows, full = evidence(group)
                resumed_rows, resumed = evidence(Path(temp) / "resumed" / group.name)
                self.assertEqual(rows, resumed_rows)
                for left, right in zip(full, resumed):
                    self.assertEqual(left["models"], right["models"])
                    self.assertEqual(left["schedule"], right["schedule"])
                    np.testing.assert_array_equal(left["observation"], right["observation"])
                    np.testing.assert_array_equal(left["jax_rng"], right["jax_rng"])
                    for replica in (left, right):
                        self.assertEqual(len(replica["replay"]), 6)
                        self.assertEqual(replica["replay"]._observations[0].tolist(), [0., 0., 0.])
                    np.testing.assert_array_equal(left["replay"]._actions[:6], right["replay"]._actions[:6])
                for row in rows:
                    branches.add(row["branch"])
                    gradients += int("gradients" in row)
                    matched += int(row["branch"].endswith("matched"))
                    if row["raw_steps"] == 2:
                        self.assertIn("return_marker", row)
                    if row["raw_steps"] == 6:
                        self.assertEqual(row["return_marker"]["completed_episodes"], 1)
                        self.assertIsNotNone(row["return_marker"]["mean_episode_return"])
            self.assertEqual((len(branches), gradients, matched), (12, 12, 24))
