"""CPU contracts for balanced longitudinal Pilot 2."""
import unittest
from types import SimpleNamespace
from experiments.exp12.exp3_pilot2_unified_contract import (
    PROTOCOL, PARENTS, CHECKPOINT_COUNT, evaluation_step, validate_progress)
from experiments.exp12.replay_exp2_contract import checkpoints
from experiments.exp12.exp3_pilot2_wandb import longitudinal_rows
from infra.nrp.exp3_pilot2_jobs import build_jobs
from tests.test_exp3_pilot2_jobs import Pilot2JobTests


class UnifiedTests(unittest.TestCase):
    def test_population_and_schedule(self):
        self.assertEqual(len(set(PARENTS)), 16)
        self.assertEqual({k[1] for k in PARENTS}, {1, 2})
        self.assertEqual(len({k[0] for k in PARENTS}), 4)
        self.assertEqual(CHECKPOINT_COUNT, 15)
        schedule = checkpoints(990002)
        self.assertEqual((schedule[0], schedule[-1]), (66001, 990002))
        self.assertEqual(validate_progress(schedule, 0, [], None), schedule[0])
        self.assertEqual(validate_progress(schedule, schedule[1], schedule[:1], schedule[1]), schedule[1])
        self.assertIsNone(validate_progress(schedule, schedule[-1], schedule, None))
        with self.assertRaises(ValueError):
            validate_progress(schedule, schedule[1], [], None)
        with self.assertRaises(ValueError):
            validate_progress(schedule, schedule[1], [schedule[1]], None)

    def test_dynamic_checkpoint_binding(self):
        checks = checkpoints(990002)
        for i, step in enumerate(checks, 1):
            ref = SimpleNamespace(trainer=SimpleNamespace(update_step=step),
                                  checks=checks, update_budget=checks[-1])
            binding = dict(protocol=PROTOCOL, checkpoint_index=i,
                           offline_critic_updates=step, critic_update_budget=checks[-1],
                           normalized_progress=step / checks[-1])
            self.assertEqual(evaluation_step(ref, binding), step)
            with self.assertRaises(ValueError):
                evaluation_step(ref, dict(binding, offline_critic_updates=step+1))

    def test_scalar_axes(self):
        rows = [{"raw_steps": 2, "interaction": 1, "reward": 1.0,
                 "return_marker": {"mean_episode_return": 5.0},
                 "updates": [{"tick": 1, "applied_kl": .003}, {"tick": 2, "applied_kl": .002}]}]
        binding = dict(checkpoint_index=3, offline_critic_updates=198001, normalized_progress=.2)
        out = list(longitudinal_rows(rows, binding))
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0]["return_marker/mean_episode_return"], 5.0)
        self.assertEqual([r["optimizer_step"] for r in out[1:]], [1, 2])
        self.assertTrue(all(r["checkpoint_index"] == 3 for r in out))

    def test_ten_jobs_no_queue_deadline(self):
        fixture = Pilot2JobTests()
        fixture.setUp()
        jobs = build_jobs(**fixture.args, unified=True)
        self.assertEqual(len(jobs), 10)
        for job in jobs:
            self.assertNotIn("activeDeadlineSeconds", job["spec"])
            pod = job["spec"]["template"]["spec"]
            self.assertEqual(pod["containers"][0]["resources"]["requests"]["nvidia.com/gpu"], 1)
            self.assertIn("exp3_pilot2_unified_pool", pod["containers"][0]["command"][2])
            self.assertIn("/data/output/exp3-pilot2-unified/pool", pod["containers"][0]["command"][2])
