import unittest
from bench import CASES, summarize


class Summary(unittest.TestCase):
    def test_cutoff(self):
        stats = summarize([(10, "update", 20), (15, "start", 22), (20, "end", 22),
                           (2100, "start", 42000), (2111, "end", 42000)], 10)
        self.assertEqual(stats["updates_s"], 20)
        self.assertEqual(stats["checkpoints_s"], [5])
        self.assertEqual(stats["incomplete_checkpoint_s"], 10)

    def test_matrix(self):
        self.assertEqual(set(CASES), {"L","S","LL","SS","LS","LLL","SSS","LLS","LSS"})
        self.assertEqual(summarize([], 0)["checkpoints_s"], [])
