"""Exercise Pilot 2 W&B idempotence using a network-free SDK double."""
from types import SimpleNamespace
import tempfile
import unittest

from experiments.exp12.exp3_pilot2_journal import BranchJournal
from experiments.exp12.exp3_pilot2_wandb import publish_group, _verified_resume_offset


class Run:
    def __init__(self):
        self._step, self.config, self.history = 0, {}, []
        self.resumed = False
        self.stale_step = False

    @property
    def step(self):
        return 0 if self.resumed and self.stale_step else self._step

    @property
    def lastHistoryStep(self):
        return self._step - 1

    def log(self, row, *, step, commit):
        if step != self._step or not commit:
            raise ValueError("wrong step")
        self.history.append(dict(row, _step=step))
        self._step += 1

    def finish(self, **kwargs):
        pass

    def scan_history(self, *, keys, min_step, max_step):
        return self.history[min_step:max_step]


class Client:
    def __init__(self):
        self.runs = {}

    def init(self, *, project, entity, id, name, resume, mode):
        assert resume == "allow" and mode == "online"
        path = f"{entity}/{project}/{id}"
        if path in self.runs:
            self.runs[path].resumed = True
        else:
            self.runs[path] = Run()
        return self.runs[path]

    def Api(self):
        return SimpleNamespace(run=self.runs.__getitem__)


class WandbTests(unittest.TestCase):
    def test_resume_uses_verified_remote_history_when_sdk_step_is_stale(self):
        with tempfile.TemporaryDirectory() as temp:
            branch = "C-small-frozen-matched"
            journal = BranchJournal(temp, dict(branches=[["C", "small", "frozen", "matched"]],
                                               parent=dict(environment="test", seed=1), horizon=20))
            client = Client()
            journal.save({}, [dict(branch=branch, raw_steps=1)])
            publish_group(journal, "fixture", client=client)
            next(iter(client.runs.values())).stale_step = True
            journal.save({}, [dict(branch=branch, raw_steps=2)])
            publish_group(journal, "fixture", client=client)
            self.assertEqual(next(iter(client.runs.values()))._step, 2)

    def test_resume_fails_closed_when_remote_history_is_not_available(self):
        remote = SimpleNamespace(lastHistoryStep=-1, config={})
        client = SimpleNamespace(Api=lambda: SimpleNamespace(run=lambda _: remote))
        with self.assertRaisesRegex(ValueError, "history not yet available"):
            _verified_resume_offset(client, "entity/project/id", [{"x": 1}], "fingerprint", timeout=0)

    def test_reused_learning_stock_resumes_across_all_three_projects(self):
        with tempfile.TemporaryDirectory() as temp:
            branch = "B-small-learning-stock"
            journal = BranchJournal(temp, dict(branches=[["B", "small", "learning", "stock"]],
                                               parent=dict(environment="test", seed=1), horizon=20))
            client = Client()
            journal.save({}, [dict(branch=branch, raw_steps=1)])
            publish_group(journal, "fixture", client=client)
            journal.save({}, [dict(branch=branch, raw_steps=2)])
            publish_group(journal, "fixture", client=client)
            publish_group(journal, "fixture", client=client)
            self.assertEqual(len(client.runs), 3)
            self.assertTrue(all(run.step == 2 for run in client.runs.values()))
            for run in client.runs.values():
                self.assertEqual([r["raw_steps"] for r in run.history], [1, 2])
            first = next(iter(client.runs.values()))
            first.history[1]["pilot2_row_sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "differs from committed"):
                publish_group(journal, "fixture", client=client)

    def test_mismatched_configuration_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            journal = BranchJournal(temp, dict(branches=[["C", "small", "frozen", "matched"]],
                                               parent=dict(environment="test", seed=1), horizon=20))
            journal.save({}, [dict(branch="C-small-frozen-matched", raw_steps=1)])
            client = Client()
            publish_group(journal, "fixture", client=client)
            next(iter(client.runs.values())).config["pilot2_config_sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "binding differs"):
                publish_group(journal, "fixture", client=client)
