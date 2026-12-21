"""Short real-model CPU qualification: two checkpoints, all conditions and restart."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import wandb

from experiments.online_exp2 import OnlineExp2
from experiments.exp12.replay_exp2_heldout import HeldoutReplayPilot
from experiments.exp12 import exp3_pilot2_unified as unified
from experiments.exp12.exp3_pilot2_unified import run_longitudinal, training_fingerprint
from experiments.exp12.exp3_pilot2_unified_contract import (
    ASSAY_POSITIONS, PROTOCOL_V1, PROTOCOL_V2)
from experiments.exp12.exp3_pilot2_runner import run_parent
from experiments.exp12.exp3_pilot2_journal import BranchJournal
from tests.test_online_exp2_driver import cfg, tiny_envs, tiny_eval_env


def fixture(root):
    reference = object.__new__(HeldoutReplayPilot)
    config = cfg()
    config.agent.actor_hidden_dim = 8
    config.agent.actor_num_blocks = 1
    config.online_exp2.branch_raw_steps = 5000
    config.online_exp2.measurement_raw_steps = [0, 2500, 5000]
    OnlineExp2.__init__(reference, config, str(root))
    reference.parent = dict(environment="fixture", seed=1, architecture="D2W512")
    reference.update_budget = 2
    reference.checks = reference.probes = [1, 2]
    reference.heldout_path = root / "heldout.npz"
    encoded = json.dumps(dict(parent=reference.parent, protocol="exp2-heldout-v1", raw_steps=5000), sort_keys=True)
    if not reference.heldout_path.exists():
        np.savez(reference.heldout_path, observation=np.ones((4, 3), np.float32),
                 identity_sha256=hashlib.sha256(encoded.encode()).hexdigest(), identity_json=encoded)
    reference.heldout_sha = hashlib.sha256(reference.heldout_path.read_bytes()).hexdigest()
    trainer = reference.trainer
    trainer.observations, _ = trainer.train_env.reset()
    trainer.eval_env.reset()
    trainer.timestep = None
    for i in range(8):
        trainer.buffer.add(dict(observation=np.full((1, 3), i/10, np.float32),
                                next_observation=np.full((1, 3), (i+1)/10, np.float32),
                                action=np.zeros((1, 2), np.float32), reward=np.ones(1, np.float32),
                                terminated=np.zeros(1, bool), truncated=np.zeros(1, bool)))
    reference.fresh_done = True
    return reference


def rows(root):
    result = {}
    for pointer in sorted(root.glob("checkpoint-*/*/LATEST.json")):
        binding = json.loads(pointer.read_text())["binding"]
        journal = BranchJournal(pointer.parent, binding)
        assert journal.restore()["complete"]
        result[str(pointer.relative_to(root))] = list(journal.rows())
    return result


@pytest.mark.parametrize("prefix", ["0", "1"])
def test_two_checkpoints_restart_matches_uninterrupted(tmp_path, monkeypatch, prefix):
    cadence = 1

    def short(*args, **kwargs):
        return run_parent(*args, **kwargs, horizon=6, save_every=cadence)

    with patch("experiments.exp12.trainer.create_envs", tiny_envs), patch(
            "experiments.online_exp2.create_eval_env", tiny_eval_env), patch(
            "experiments.exp12.exp3_pilot2_runner._branch_env", lambda *_: tiny_eval_env()), patch(
            "experiments.exp12.exp3_pilot2_runner.FROZEN_GRADIENT_INTERVAL", 2), patch(
            "experiments.exp12.exp3_pilot2_runner.RETURN_MARKERS", (2, 6)), patch(
            "experiments.exp12.exp3_pilot2_unified.CHECKPOINT_COUNT", 2), patch(
            "experiments.exp12.exp3_pilot2_unified_contract.CHECKPOINT_COUNT", 2), patch(
            "experiments.exp12.exp3_pilot2_runner.run_parent", short):
        def execute(name, interrupt=False):
            output = tmp_path / name
            ref = fixture(output / "reference")
            try:
                success = run_longitudinal(ref, output, source_commit=ref.source_commit,
                                           stop=lambda: interrupt and ref.trainer.update_step == 2,
                                           wandb_entity=None, protocol=PROTOCOL_V1)
                return success, training_fingerprint(ref)
            finally:
                ref.trainer.close()
                wandb.finish()
        monkeypatch.delenv("PILOT2_SHARED_PREFIX", raising=False)
        ok, full = execute("full")
        assert ok
        # Exercise the unified default on the interrupted copy, retaining a
        # per-interaction save control for an exact comparison of every row.
        monkeypatch.setenv("PILOT2_SHARED_PREFIX", prefix)
        cadence = None
        ok, _ = execute("resumed", interrupt=True)
        assert not ok
        ok, resumed = execute("resumed")
        assert ok
        assert full == resumed
        assert rows(tmp_path / "full") == rows(tmp_path / "resumed")
        assert len(rows(tmp_path / "full")) == 20


def shadow_rows(output):
    lines = (output / "reference" / "shadow_updates.jsonl").read_text().splitlines()
    return [{k: v for k, v in json.loads(x).items() if k != "source_sha256"} for x in lines]


def full_schedule(output, protocol, stop=lambda ref: False, cadence=None):
    """Run the real 15-position contract on the tiny fixture; one critic update per position."""
    positions = {}
    original = unified.save_progress

    def recorded(reference, stream):
        original(reference, stream)
        done = reference.trainer.extra_state.get(unified.COMPLETED, [])
        if done and done[-1] not in positions:
            positions[done[-1]] = training_fingerprint(reference)

    def short(*args, **kwargs):
        return run_parent(*args, **kwargs, horizon=4, save_every=cadence)

    with patch("experiments.exp12.trainer.create_envs", tiny_envs), patch(
            "experiments.online_exp2.create_eval_env", tiny_eval_env), patch(
            "experiments.exp12.exp3_pilot2_runner._branch_env", lambda *_: tiny_eval_env()), patch(
            "experiments.exp12.exp3_pilot2_runner.FROZEN_GRADIENT_INTERVAL", 2), patch(
            "experiments.exp12.exp3_pilot2_runner.RETURN_MARKERS", (2, 4)), patch(
            "experiments.exp12.exp3_pilot2_runner.run_parent", short), patch.object(
            unified, "save_progress", recorded):
        ref = fixture(output / "reference")
        ref.update_budget = 15
        ref.checks = ref.probes = list(range(1, 16))
        try:
            ok = run_longitudinal(ref, output, source_commit=ref.source_commit,
                                  stop=lambda: stop(ref), wandb_entity=None, protocol=protocol)
            return ok, training_fingerprint(ref), positions
        finally:
            ref.trainer.close()
            wandb.finish()


def test_five_assay_critic_path_matches_fifteen_assays(tmp_path, monkeypatch):
    """Critic records, critic state and shadow fingerprints match at all 15 positions."""
    monkeypatch.delenv("PILOT2_SHARED_PREFIX", raising=False)
    ok1, final1, at1 = full_schedule(tmp_path / "v1", PROTOCOL_V1)
    ok2, final2, at2 = full_schedule(tmp_path / "v2", PROTOCOL_V2)
    assert ok1 and ok2
    assert final1 == final2
    assert sorted(at1) == sorted(at2) == list(range(1, 16))
    assert at1 == at2
    assert shadow_rows(tmp_path / "v1") == shadow_rows(tmp_path / "v2")
    dirs = sorted(p.name for p in (tmp_path / "v2").glob("checkpoint-*"))
    assert [int(d[11:13]) for d in dirs] == list(ASSAY_POSITIONS[PROTOCOL_V2])
    one, two = rows(tmp_path / "v1"), rows(tmp_path / "v2")
    assert len(one) == 150 and len(two) == 50
    # Branch records at a shared assay position are identical across protocols.
    assert {k: v for k, v in one.items() if k.split("/")[0] in dirs} == two


def test_five_assay_restart_matches_uninterrupted(tmp_path, monkeypatch):
    monkeypatch.delenv("PILOT2_SHARED_PREFIX", raising=False)
    ok, full, at_full = full_schedule(tmp_path / "full", PROTOCOL_V2, cadence=1)
    assert ok
    out = tmp_path / "resumed"
    # Stop at a critic-only position, then inside the assay at position 8.
    ok, _, _ = full_schedule(out, PROTOCOL_V2, lambda ref: ref.trainer.update_step == 2)
    assert not ok
    ok, _, _ = full_schedule(out, PROTOCOL_V2, lambda ref: any(
        out.glob("checkpoint-08-*/*/LATEST.json")))
    assert not ok
    with pytest.raises(ValueError, match="another Pilot 2 protocol"):
        full_schedule(out, PROTOCOL_V1)
    ok, resumed, _ = full_schedule(out, PROTOCOL_V2)
    assert ok and resumed == full
    assert rows(tmp_path / "full") == rows(out)
    assert shadow_rows(tmp_path / "full") == shadow_rows(out)
