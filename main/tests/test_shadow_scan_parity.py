"""Scanned pilot shadow updates match the eager per-update path."""

import io
import json
import tempfile
import unittest
from pathlib import Path

import jax
import numpy as np

from experiments.online_exp2 import OnlineExp2
from tests.test_revised_exp2_runner import patches, revised_cfg

# Hash fields that depend only on batches, indices, keys and actor snapshots.
EXACT = ("batch_sha256", "indices_sha256", "reference_actor_snapshot_sha256",
         "interaction_step", "raw_env_steps", "reference_update_step")


class ShadowScanParityTest(unittest.TestCase):
    def test_scan_matches_eager_per_update_path(self):
        with tempfile.TemporaryDirectory() as tmp, patches():
            runner = OnlineExp2(revised_cfg(), tmp)
            trainer = runner.trainer
            trainer.start()
            for i in range(8):
                trainer.buffer.add({'observation': np.full((1, 3), i / 10, np.float32),
                    'next_observation': np.full((1, 3), (i + 1) / 10, np.float32),
                    'action': np.zeros((1, 2), np.float32), 'reward': np.array([1.], np.float32),
                    'terminated': np.array([False]), 'truncated': np.array([False])})
            actor = trainer._sac_agent.actor.params
            temperature = trainer._sac_agent.temperature.params
            log = Path(tmp) / 'shadow_updates.jsonl'
            for step in range(3):
                sampled = [trainer.buffer.sample(return_indices=True) for _ in range(2)]
                batches = {k: np.stack([b[k] for b, _ in sampled]) for k in sampled[0][0]}
                indices = np.stack([idx for _, idx in sampled])
                # Distinct per-update snapshots exercise the scan's per-slice actor rebuild.
                snapshots = {
                    'actor': jax.tree.map(lambda x: np.stack([x, x + .01 * (step + 1)]), actor),
                    'temperature': jax.tree.map(lambda x: np.stack([x, x]), temperature),
                }
                shadows, key = runner.shadows, runner.key
                eager_log = io.StringIO()
                runner._shadow_updates(trainer, batches, indices, snapshots, log_stream=eager_log)
                eager, eager_key = runner.shadows, runner.key
                runner.shadows, runner.key = shadows, key
                log.unlink(missing_ok=True)
                runner._shadow_updates(trainer, batches, indices, snapshots)
                np.testing.assert_array_equal(np.asarray(eager_key), np.asarray(runner.key))
                for name in ('small', 'large'):
                    self.assertEqual(eager[name].updates, runner.shadows[name].updates)
                    self.assertIs(eager[name].fresh_params, runner.shadows[name].fresh_params)
                    # jit+scan fuses ops differently from eager dispatch; float32 drift ~1e-6.
                    for left, right in zip(
                            jax.tree.leaves((eager[name].critic, eager[name].target)),
                            jax.tree.leaves((runner.shadows[name].critic, runner.shadows[name].target))):
                        np.testing.assert_allclose(left, right, rtol=1e-4, atol=1e-4)
                old = [json.loads(line) for line in eager_log.getvalue().splitlines()]
                new = [json.loads(line) for line in log.read_text().splitlines()]
                self.assertEqual(len(old), 2)
                self.assertEqual(len(new), 2)
                for left, right in zip(old, new):
                    self.assertEqual(sorted(left), sorted(right))
                    for field in EXACT:
                        self.assertEqual(left[field], right[field])
                    for field in ('small_loss', 'large_loss', 'small_target_q_mean',
                                  'large_target_q_mean'):
                        np.testing.assert_allclose(left[field], right[field], rtol=1e-4, atol=1e-4)
            trainer.close()


if __name__ == '__main__':
    unittest.main()
