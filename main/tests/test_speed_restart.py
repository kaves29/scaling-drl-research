import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_official_exp2 import official_cfg, patches, official
from experiments.exp12 import trainer
from experiments import online_exp2 as driver


class Interrupted(Exception):
    pass


class Recovery(unittest.TestCase):
    def test_restart(self):
        with tempfile.TemporaryDirectory() as tmp, patches(), patch.dict(os.environ, {"WANDB_DIR": tmp}):
            def execute(name, stage=None):
                def config():
                    cfg = official_cfg()
                    cfg.online_exp2.training_interactions = 6
                    return cfg
                import wandb
                wandb.teardown()
                root = Path(tmp) / name
                run = official.OfficialExp2(config(), str(root))
                if stage:
                    target, method, when = {
                        "before": (run, "_after_update", False),
                        "computed": (driver, "paired_shadow_update_scan", True),
                        "logged": (run, "_after_update", True),
                        "queued": (run, "_write_records", True),
                        "writing": (run, "_save_shadow", True),
                        "published": (trainer, "commit_state_dir", True),
                    }[stage]
                    original = getattr(target, method)
                    release = threading.Event()

                    def fail(*args, **kwargs):
                        if run.trainer.raw_env_steps <= 4:
                            return original(*args, **kwargs)
                        if stage == "queued":
                            build, = args

                            def blocked():
                                if not release.wait(10):
                                    raise TimeoutError("writer never released")
                                return build()

                            original(blocked)
                            try:
                                self.assertFalse(run._pending.done())
                                raise Interrupted(stage)
                            finally:
                                release.set()
                        if when:
                            result = original(*args, **kwargs)
                            if stage == "logged":
                                run._drain()
                            if stage == "computed":
                                import jax
                                jax.block_until_ready(result[1])
                        raise Interrupted(stage)

                    with patch.object(target, method, fail), self.assertRaises(Interrupted):
                        run.run()
                    wandb.teardown()
                    run = official.OfficialExp2(config(), str(root))
                run.run()
                return (root / "shadow_updates.jsonl").read_bytes(), run._state_hashes(run.trainer)

            records, state = execute("control")
            for stage in os.getenv("FAULT_STAGES", "before computed logged queued writing published").split():
                with self.subTest(stage=stage):
                    other, restored = execute(stage, stage)
                    print(stage, "changed", [k for k in state if state[k] != restored[k]],
                          "records", len(records.splitlines()), len(other.splitlines()), records == other, flush=True)
                    self.assertEqual(state, restored)
                    self.assertEqual(len(records.splitlines()), len(other.splitlines()))
                    self.assertTrue(records == other)
