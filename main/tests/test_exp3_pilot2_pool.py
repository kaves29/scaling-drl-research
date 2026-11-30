import hashlib
import json
import multiprocessing
import tempfile
import time
import unittest
from pathlib import Path

from infra.nrp.exp3_pilot2_pool import bind_pool, load_admissions, try_claim, work


def _pool_worker(root, receipts, completed):
    def execute(receipt, output, stop):
        time.sleep(0.03)
        completed.append(receipt["parent"]["seed"])
        return True
    work(Path(root), receipts, {"source_commit": "fixture"}, lambda: False, execute)


def _hold_claim(path, ready):
    with try_claim(Path(path)) as acquired:
        if acquired:
            ready.set()
            while True:
                time.sleep(1)


class PoolSafetyTests(unittest.TestCase):
    def test_admissions_require_exact_digest_and_unique_identity(self):
        row = dict(type="RESTORE_OK", updates=66001,
                   parent={"environment": "dog-run", "seed": 1, "architecture": "D2W512"},
                   parent_source_commit="a" * 40, config_sha256="b" * 64,
                   source_sha256="c" * 64, checkpoint_sha256="d" * 64,
                   payload_sha256="e" * 64, heldout_sha256="f" * 64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "admissions.json"
            data = json.dumps(dict(protocol="exp3-pilot2-restore-v1", receipts=[row])).encode()
            path.write_bytes(data)
            self.assertEqual(len(load_admissions(path, hashlib.sha256(data).hexdigest())), 1)
            with self.assertRaises(ValueError):
                load_admissions(path, "0" * 64)
            duplicate = json.dumps(dict(protocol="exp3-pilot2-restore-v1", receipts=[row, row])).encode()
            path.write_bytes(duplicate)
            with self.assertRaises(ValueError):
                load_admissions(path, hashlib.sha256(duplicate).hexdigest())

    def test_pool_binding_rejects_changed_source_and_lock_excludes_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bind_pool(root, {"source_commit": "one"})
            with self.assertRaises(ValueError):
                bind_pool(root, {"source_commit": "two"})
            with try_claim(root / "claim") as first:
                self.assertTrue(first)
                with try_claim(root / "claim") as second:
                    self.assertFalse(second)
            with try_claim(root / "claim") as third:
                self.assertTrue(third)

    def test_two_workers_replace_finished_tasks_without_duplicates(self):
        with tempfile.TemporaryDirectory() as directory, multiprocessing.Manager() as manager:
            receipts = {(f"env-{seed}", seed, "small"): {"parent": {"seed": seed}}
                        for seed in range(8)}
            completed = manager.list()
            workers = [multiprocessing.Process(target=_pool_worker,
                        args=(directory, receipts, completed)) for _ in range(2)]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(20)
                self.assertEqual(worker.exitcode, 0)
            self.assertEqual(sorted(completed), list(range(8)))

    def test_claim_recovers_after_worker_terminates(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = str(Path(directory) / "claim")
            ready = multiprocessing.Event()
            worker = multiprocessing.Process(target=_hold_claim, args=(lock, ready))
            worker.start()
            try:
                self.assertTrue(ready.wait(10))
                worker.terminate()
                worker.join(10)
                with try_claim(Path(lock)) as acquired:
                    self.assertTrue(acquired)
            finally:
                if worker.is_alive():
                    worker.kill()
                    worker.join()

    def test_idle_worker_exits_when_other_worker_has_the_only_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "dog-run_seed1_reference_small"
            output.mkdir()
            receipts = {("dog-run", 1, "small"): {"parent": {"seed": 1}}}
            calls = []
            with try_claim(output / ".claim.lock") as claimed:
                self.assertTrue(claimed)
                start = time.monotonic()
                work(root, receipts, {}, lambda: False,
                     lambda *args: calls.append(args))
                self.assertLess(time.monotonic() - start, 1)
            self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
