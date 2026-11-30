"""The compatibility bridge must reject altered writer files."""
import unittest
from unittest.mock import patch

from experiments.exp12.exp3_pilot2_restore import WRITER_COMMIT, verify_source_compatibility


class SourceCompatibilityTests(unittest.TestCase):
    def _check(self, diff, status="", runner="runner"):
        def git(command, **kwargs):
            if "rev-parse" in command:
                return "runner\n"
            if "status" in command:
                return status
            if "diff" in command:
                return diff
            raise AssertionError(command)
        with patch("subprocess.check_output", side_effect=git):
            verify_source_compatibility("/repo", WRITER_COMMIT, runner)

    def test_allows_only_explicit_pilot_additions(self):
        self._check("A\tmain/experiments/exp12/exp3_pilot2_runner.py\n")

    def test_rejects_changed_writer_and_unrelated_addition(self):
        for diff in ("M\tmain/experiments/online_exp2.py\n", "A\tmain/jax.py\n"):
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                self._check(diff)

    def test_rejects_dirty_or_wrong_commit(self):
        with self.assertRaises(ValueError):
            self._check("", status=" M source.py\n")
        with self.assertRaises(ValueError):
            self._check("", runner="other")


if __name__ == "__main__":
    unittest.main()
