"""Qualification tests for Pilot 2 KL cap and paired matching."""
import importlib.util
import math
from pathlib import Path
import unittest

path = Path(__file__).parents[1] / 'experiments/exp12/exp3_pilot2_controls.py'
spec = importlib.util.spec_from_file_location('pilot2_controls', path)
controls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controls)


class Pilot2ControlTests(unittest.TestCase):
    def test_over_cap_rejects_when_no_scale_meets_tolerance(self):
        with self.assertRaises(ValueError):
            controls.cap_step(lambda fraction: 0.0 if fraction == 0 else 1.0, 0.01)

    def test_matched_invalid_proposal_skips_both(self):
        self.assertEqual(controls.match_steps(lambda _: math.nan, lambda _: 0.01),
                         ((0.0, 0.0), (0.0, 0.0), 'invalid_kl'))

    def test_matched_unreachable_target_skips_both(self):
        self.assertEqual(controls.match_steps(lambda x: 0.01*x, lambda x: 0.0 if x == 0 else 1.0),
                         ((0.0, 0.0), (0.0, 0.0), 'match_tolerance'))

    def test_invalid_candidate_kl_skips_both(self):
        def invalid_midpoint(x):
            return float('nan') if x == 0.5 else x * 0.02
        self.assertEqual(controls.match_steps(lambda x: x * 0.01, invalid_midpoint),
                         ((0.0, 0.0), (0.0, 0.0), 'invalid_kl'))

    def test_refinement_budget_is_at_most_twelve(self):
        with self.assertRaises(ValueError):
            controls.cap_step(lambda x: x, 0.01, refinements=13)

    def test_zero_proposal_skips_both(self):
        self.assertEqual(controls.match_steps(lambda _: 0.0, lambda _: 0.01),
                         ((0.0, 0.0), (0.0, 0.0), 'zero_target'))

    def test_positive_tiny_proposals_are_not_treated_as_zero(self):
        self.assertEqual(controls.match_steps(lambda _: 1e-8, lambda _: 1e-8),
                         ((1.0, 1.0), (1e-8, 1e-8), None))

    def test_unreachable_tiny_target_with_zero_scale_skips_both(self):
        self.assertEqual(controls.match_steps(lambda x: 1e-9*x, lambda x: x),
                         ((0.0, 0.0), (0.0, 0.0), 'zero_update'))

    def test_capped_valid_and_stock_update(self):
        fraction, kl = controls.cap_step(lambda x: 0.04*x*x, 0.01)
        self.assertLessEqual(kl, 0.01)
        self.assertGreaterEqual(kl, 0.0095)
        self.assertAlmostEqual(fraction, 0.5, places=2)
        self.assertEqual(controls.cap_step(lambda x: 0.005*x, 0.01), (1.0, 0.005))

    def test_matched_valid_updates_meet_target(self):
        fractions, kls, reason = controls.match_steps(lambda x: 0.01*x*x, lambda x: 0.04*x*x)
        self.assertIsNone(reason)
        self.assertEqual(fractions[0], 1.0)
        self.assertLessEqual(kls[1], kls[0])
        self.assertLessEqual(abs(kls[1] - kls[0]), 0.05 * kls[0])


if __name__ == '__main__':
    unittest.main()
