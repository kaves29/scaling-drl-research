import unittest
from bench import CASES, summarize, compare_records
import tempfile
import json
from pathlib import Path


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

    def test_record_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            def row(source, index):
                return json.dumps(dict(reference_update_step=index, source_sha256=source*64)) + "\n"
            a.write_text(row("a", 0) + row("a", 1))
            b.write_text(row("b", 0) + "partial")
            self.assertEqual(compare_records(a, b), 1)
            b.write_text(row("b", 0) * 2)
            with self.assertRaises(ValueError):
                compare_records(a, b)
