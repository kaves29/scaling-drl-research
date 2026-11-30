import unittest
from experiments.exp12.exp3_pilot2_unified_aggregate import aggregate, paired_contrasts, sample_stats
from experiments.exp12.exp3_pilot2_design import BRANCHES


class AggregationTests(unittest.TestCase):
    def test_paired_stock_reuse_and_missing_episodes(self):
        values = {"-".join(map(str, b)): 5.0 for b in BRANCHES}
        values["A-small-learning-0.003"] = 8.0
        values["B-large-frozen-stock"] = None
        contrasts = paired_contrasts(values)
        self.assertEqual(contrasts["A/small/0.003/cap-minus-stock"], 3.0)
        self.assertIsNone(contrasts["B/large/learning-minus-frozen"])
        self.assertIsNone(sample_stats([5.0, None])["sd"])

    def test_combined_regime_does_not_double_seed_count(self):
        records = []
        for seed, small, large in ((1, 1.0, 9.0), (2, 3.0, 11.0)):
            for regime, value in (("small", small), ("large", large)):
                records.append(dict(environment="dog-run", seed=seed, reference_regime=regime,
                                    checkpoint_index=1, branch_raw_steps=20000, branches={},
                                    contrasts={"test": value}))
        combined = next(r for r in aggregate(records) if r["reference_regime"] == "combined")
        self.assertEqual(combined["n"], 2)
        self.assertEqual(combined["mean"], 6.0)
        self.assertAlmostEqual(combined["sd"], 2**.5)
        with self.assertRaises(ValueError):
            aggregate(records[:-1])
