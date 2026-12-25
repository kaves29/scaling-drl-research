"""State invariants for committing controlled actor proposals."""
import importlib.util
import pathlib
import unittest
from dataclasses import dataclass, replace

import jax.numpy as jnp
import numpy as np

path = pathlib.Path(__file__).parents[1] / 'experiments/exp12/exp3_pilot2_actor.py'
spec = importlib.util.spec_from_file_location('pilot2_actor_commit', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

@dataclass(frozen=True)
class Actor:
    params: dict
    opt_state: tuple
    update_step: int
    def replace(self, **kwargs):
        return replace(self, **kwargs)

class ActorCommitTests(unittest.TestCase):
    def setUp(self):
        self.old = Actor({'w': jnp.array([2.0, 4.0])}, ('old',), 3)
        self.new = Actor({'w': jnp.array([6.0, 8.0])}, ('new',), 4)

    def test_success_scales_only_parameters_and_commits_proposed_optimizer(self):
        result = module.commit_actor(self.old, self.new, 0.25, skip=False)
        np.testing.assert_allclose(result.params['w'], [3., 5.])
        self.assertEqual(result.opt_state, ('new',))
        self.assertEqual(result.update_step, 4)
        np.testing.assert_allclose(self.old.params['w'], [2., 4.])
        np.testing.assert_allclose(self.new.params['w'], [6., 8.])

    def test_skip_preserves_whole_original_state(self):
        self.assertIs(module.commit_actor(self.old, self.new, 0.5, skip=True), self.old)

    def test_invalid_fraction_cannot_commit(self):
        for value in (-0.1, 1.1, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                module.commit_actor(self.old, self.new, value, skip=False)

    def test_paired_skip_rolls_back_both(self):
        result = module.commit_pair((self.old, self.old), (self.new, self.new), (0.5, 0.9), skip=True)
        self.assertIs(result[0], self.old)
        self.assertIs(result[1], self.old)

    def test_paired_success_commits_both_scales(self):
        result = module.commit_pair((self.old, self.old), (self.new, self.new), (0.5, 1.0), skip=False)
        np.testing.assert_allclose(result[0].params['w'], [4., 6.])
        np.testing.assert_allclose(result[1].params['w'], [6., 8.])
        self.assertEqual(result[0].opt_state, ('new',))
        self.assertEqual(result[1].opt_state, ('new',))

    def test_capped_success_commits_single_proposal_and_records_kl(self):
        result, info = module.capped_update(self.old, self.new, lambda scale: 0.04 * scale, 0.01)
        self.assertEqual(result.opt_state, ('new',))
        self.assertLessEqual(info['applied_kl'], 0.01)
        self.assertLess(abs(info['applied_kl'] - 0.01), 0.0005)
        self.assertEqual(info['proposed_kl'], 0.04)
        self.assertIsNone(info['skip_reason'])

    def test_capped_invalid_and_unmatchable_preserve_optimizer(self):
        for fn, reason in ((lambda _: float('nan'), 'invalid_kl'),
                           (lambda x: 0.0 if x == 0 else 1.0, 'match_tolerance')):
            result, info = module.capped_update(self.old, self.new, fn, 0.01)
            self.assertIs(result, self.old)
            self.assertEqual(info['skip_reason'], reason)

    def test_pair_invalid_skips_both_optimizer_states(self):
        result, info = module.matched_update((self.old, self.old), (self.new, self.new),
                                             (lambda x: x * 0.01, lambda x: float('nan')))
        self.assertIs(result[0], self.old)
        self.assertIs(result[1], self.old)
        self.assertEqual(info['skip_reason'], 'invalid_kl')

    def test_pair_success_matches_and_records_target(self):
        result, info = module.matched_update((self.old, self.old), (self.new, self.new),
                                             (lambda x: x * 0.01, lambda x: x * 0.04))
        self.assertEqual(result[0].opt_state, ('new',))
        self.assertEqual(result[1].opt_state, ('new',))
        self.assertEqual(info['target_kl'], 0.01)
        self.assertAlmostEqual(info['applied_kls'][0], info['applied_kls'][1], delta=0.0005)

    def test_kl_evaluator_uses_old_to_candidate_and_calibration_observations(self):
        seen = []
        class Distribution:
            def __init__(self, val):
                self.distribution = self
                self.val = val
            def kl_divergence(self, other):
                return self.val + 2 * other.val
        class Policy:
            def __init__(self, value):
                self.params = {'w': jnp.array(value)}
            def apply(self, *, variables, observations):
                seen.append(np.asarray(observations).tolist())
                return Distribution(variables['params']['w'])
        old, new = Policy(2.0), Policy(6.0)
        evaluate = module.kl_evaluator(old, new, jnp.array([[10.0]]))
        self.assertEqual(evaluate(0.25), 8.0)
        self.assertEqual(seen, [[[10.0]], [[10.0]]])
        self.assertEqual(float(old.params['w']), 2.0)
        self.assertEqual(float(new.params['w']), 6.0)

if __name__ == '__main__':
    unittest.main()
