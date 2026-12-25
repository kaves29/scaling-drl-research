"""Shared pre-update warmup must reproduce every branch record and state exactly."""

import json
import pickle
from unittest.mock import patch

import numpy as np
import pytest

from experiments.exp12 import exp3_pilot2_parallel as parallel
from experiments.exp12 import exp3_pilot2_runner as runner
from experiments.exp12.exp3_pilot2_journal import BranchJournal
from infra.nrp.exp3_pilot2_profile import fixture, f


def _canonical(value, filled=None):
    """Content-only view; never-written replay slots (np.empty) are excluded."""
    if isinstance(value, np.ndarray):
        if filled is not None and value.ndim and len(value) == filled[1]:
            value = value[:filled[0]]
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, dict):
        return tuple((k, _canonical(v, filled)) for k, v in sorted(value.items(), key=str))
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(v, filled) for v in value)
    if hasattr(value, "_num_in_buffer"):
        return _canonical(vars(value), (value._num_in_buffer, value._max_length))
    if hasattr(value, "__dict__") and not callable(value):
        return _canonical(vars(value), filled)
    return pickle.dumps(value)


def _records(root):
    data = {}
    for pointer in sorted(root.glob("*/LATEST.json")):
        journal = BranchJournal(pointer.parent, json.loads(pointer.read_text())["binding"])
        state = journal.restore()
        assert state["complete"]
        # Full final branch states: models, replay contents, RNG, statistics and simulator.
        data[pointer.parent.name] = (list(journal.rows()), _canonical(state["branches"]))
    assert len(data) == 10
    return data


def _run(ref, root, binding, monkeypatch, cache, processes=1):
    monkeypatch.setenv("PILOT2_WARMUP_CACHE", cache)
    opts = dict(wandb_entity=None, horizon=24, save_every=5, checkpoint_requested=lambda: False)
    if processes == 1:
        assert runner.run_parent(ref, binding, root, **opts)
    else:
        assert parallel.run_parallel(ref, binding, root, processes=processes, **opts)
    return _records(root)



@pytest.mark.parametrize("env", ["humanoid-run", "dog-run", "myo-key-turn", "myo-pen-twirl"])
def test_shared_warmup_matches_independent_collection(tmp_path, monkeypatch, env):
    ref = fixture(tmp_path / "reference", env)
    ref.trainer.update_step = 66001
    ref.cfg.buffer.min_length = 7  # seven collections before the first update
    ref.cfg.buffer.max_length = 64
    binding = dict(source_commit="fixture", parent=ref.parent, checkpoint_sha256="test",
                   heldout_sha256=ref.heldout_sha)
    adopted = []
    original = runner._load_warmup

    def spy(*args):
        result = original(*args)
        adopted.append(result is not None)
        return result

    try:
        with patch.object(runner, "FROZEN_GRADIENT_INTERVAL", 4), patch.object(
                runner, "RETURN_MARKERS", (12, 24)), patch.object(runner, "_load_warmup", spy):
            independent = _run(ref, tmp_path / "off", binding, monkeypatch, "0")
            assert not (tmp_path / "off" / runner.WARMUP_CACHE).exists()
            shared = _run(ref, tmp_path / "on", binding, monkeypatch, "1")
        assert (tmp_path / "on" / runner.WARMUP_CACHE).exists()
        assert adopted.count(True) == 9  # every group after the producer
        assert shared == independent
        # Gradient diagnostics fall inside the shared warmup and are recomputed per group.
        rows = shared["B-small-learning-stock"][0]
        assert any("gradients" in r and not r["updates"] for r in rows)
    finally:
        ref.trainer.close()
        f.wandb.finish()


def test_shared_warmup_mismatch_falls_back(tmp_path, monkeypatch):
    ref = fixture(tmp_path / "reference", "humanoid-run")
    ref.trainer.update_step = 66001
    ref.cfg.buffer.min_length = 7
    ref.cfg.buffer.max_length = 64
    binding = dict(source_commit="fixture", parent=ref.parent, checkpoint_sha256="test",
                   heldout_sha256=ref.heldout_sha)
    try:
        with patch.object(runner, "RETURN_MARKERS", (12, 24)):
            independent = _run(ref, tmp_path / "off", binding, monkeypatch, "0")
            out = tmp_path / "on"
            out.mkdir()
            import pickle
            (out / runner.WARMUP_CACHE).write_bytes(pickle.dumps(dict(key="other", state={}, rows=[])))
            assert _run(ref, out, binding, monkeypatch, "1") == independent
    finally:
        ref.trainer.close()
        f.wandb.finish()


_original_child = parallel._child


def _warm_child(*args):
    with patch.object(runner, "FROZEN_GRADIENT_INTERVAL", 4), patch.object(
            runner, "RETURN_MARKERS", (12, 24)):
        _original_child(*args)


def test_shared_warmup_across_branch_processes(tmp_path, monkeypatch):
    ref = fixture(tmp_path / "reference", "dog-run")
    ref.trainer.update_step = 66001
    ref.cfg.buffer.min_length = 7
    ref.cfg.buffer.max_length = 64
    binding = dict(source_commit="fixture", parent=ref.parent, checkpoint_sha256="test",
                   heldout_sha256=ref.heldout_sha)
    try:
        with patch.object(runner, "FROZEN_GRADIENT_INTERVAL", 4), patch.object(
                runner, "RETURN_MARKERS", (12, 24)), patch.object(parallel, "_child", _warm_child):
            independent = _run(ref, tmp_path / "off", binding, monkeypatch, "0")
            shared = _run(ref, tmp_path / "on", binding, monkeypatch, "1", processes=4)
        assert (tmp_path / "on" / runner.WARMUP_CACHE).exists()
        assert shared == independent
    finally:
        ref.trainer.close()
        f.wandb.finish()
