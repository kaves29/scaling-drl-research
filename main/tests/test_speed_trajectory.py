"""Run from a checkout's main directory with that directory on PYTHONPATH."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from tests.test_official_exp2 import official_cfg, patches, official


class Trajectory(unittest.TestCase):
    @unittest.skipUnless(os.getenv("RECEIPT"), "set RECEIPT to a new output directory")
    def test_trajectory(self):
        self.assertEqual(os.environ["JAX_PLATFORMS"], "cpu")
        self.assertEqual(os.environ["WANDB_MODE"], "offline")
        with tempfile.TemporaryDirectory() as tmp, patches(), patch(
                "experiments.online_exp2.validate", return_value=(1000, [750, 1500], [])), patch.dict(
                os.environ, {"WANDB_DIR": tmp}):
            cfg = official_cfg()
            cfg.online_exp2.reference_raw_steps = 1500
            cfg.online_exp2.checkpoint_raw_steps = [750, 1500]
            cfg.online_exp2.training_interactions = 1000
            cfg.logging_per_interaction_step = cfg.evaluation_per_interaction_step = 2000
            root = Path(tmp) / "run"
            if hasattr(official, "configure_runtime"):
                official.configure_runtime()
            run = official.OfficialExp2(cfg, str(root))
            from experiments import online_exp2 as driver
            import numpy as np
            scan = driver.paired_shadow_update_scan

            def verify(*args, **kwargs):
                device = kwargs.get("device_batch")
                if device is not None:
                    for name, host in args[5].items():
                        self.assertEqual(host.tobytes(), np.asarray(device[name]).tobytes())
                return scan(*args, **kwargs)

            with patch.object(driver, "paired_shadow_update_scan", verify):
                run.run()
            rows = (root / "shadow_updates.jsonl").read_bytes()
            ids = [json.loads(line)["reference_update_step"] for line in rows.splitlines()]
            self.assertEqual(len(ids), 2000)
            self.assertEqual(ids, list(range(2000)))
            clean, n = re.subn(rb'("source_sha256": ")[0-9a-f]{64}"', rb'\1SOURCE"', rows)
            self.assertEqual(n, 2000)
            dest = Path(os.environ["RECEIPT"])
            dest.mkdir()
            (dest / "records").write_bytes(clean)
            state = run._state_hashes(run.trainer)
            state["records"] = hashlib.sha256(clean).hexdigest()
            (dest / "state.json").write_text(json.dumps(state, sort_keys=True))
