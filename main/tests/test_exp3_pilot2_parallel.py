"""Exercise actual spawn, publication order, unexpected death and resharding."""

import json
import os
from unittest.mock import patch
import pytest
from experiments.exp12 import exp3_pilot2_parallel as parallel
from experiments.exp12.exp3_pilot2_runner import run_parent
from experiments.exp12.exp3_pilot2_journal import BranchJournal
from experiments.exp12.exp3_pilot2_unified import training_fingerprint
from infra.nrp.exp3_pilot2_profile import fixture, f


_original_child = parallel._child


def _die_after_save(*args):
    original = BranchJournal.save

    def die(journal, state, rows):
        original(journal, state, rows)
        if not state["complete"]:
            os._exit(42)

    with patch.object(BranchJournal, "save", die):
        _original_child(*args)


def records(root):
    data = {}
    for pointer in sorted(root.glob("*/LATEST.json")):
        journal = BranchJournal(
            pointer.parent, json.loads(pointer.read_text())["binding"]
        )
        assert journal.restore()["complete"]
        data[pointer.parent.name] = list(journal.rows())
    assert len(data) == 10
    return data


def test_reshard_after_child_death(tmp_path):
    ref = fixture(tmp_path / "reference", "humanoid-run")
    ref.trainer.update_step = 66001
    binding = dict(
        source_commit="fixture",
        parent=ref.parent,
        checkpoint_sha256="test",
        heldout_sha256=ref.heldout_sha,
    )
    opts = dict(
        wandb_entity=None, horizon=8, save_every=2, checkpoint_requested=lambda: False
    )
    root = tmp_path / "resumed"
    try:
        before = training_fingerprint(ref)
        assert run_parent(ref, binding, tmp_path / "serial", **opts)
        with (
            patch.object(parallel, "_child", _die_after_save),
            pytest.raises(RuntimeError, match="child failed"),
        ):
            parallel.run_parallel(ref, binding, root, processes=2, **opts)
        assert list(root.glob("*/LATEST.json"))
        assert parallel.run_parallel(ref, binding, root, processes=3, **opts)
        assert records(root) == records(tmp_path / "serial")
        assert before == training_fingerprint(ref)
    finally:
        ref.trainer.close()
        f.wandb.finish()


def test_cooperative_stop_then_serial_resume(tmp_path):
    ref = fixture(tmp_path / "reference", "dog-run")
    ref.trainer.update_step = 66001
    binding = dict(
        source_commit="fixture",
        parent=ref.parent,
        checkpoint_sha256="test",
        heldout_sha256=ref.heldout_sha,
    )
    opts = dict(wandb_entity=None, horizon=8, save_every=2)
    root = tmp_path / "resumed"
    try:
        assert not parallel.run_parallel(
            ref,
            binding,
            root,
            processes=2,
            checkpoint_requested=lambda: any(root.glob("*/LATEST.json")),
            **opts,
        )
        assert run_parent(ref, binding, root, **opts)
        assert run_parent(ref, binding, tmp_path / "full", **opts)
        assert records(root) == records(tmp_path / "full")
    finally:
        ref.trainer.close()
        f.wandb.finish()


def test_concurrent_assignment_cannot_share_journal(tmp_path):
    from experiments.exp12.exp3_pilot2_runner import _claimed_groups, _group_list
    groups = _group_list()[:1]
    first = _claimed_groups(tmp_path, groups, {})
    next(first)
    with pytest.raises(BlockingIOError):
        next(_claimed_groups(tmp_path, groups, {}))
    first.close()
    assert len(list(_claimed_groups(tmp_path, groups, {}))) == 1


def _real_schedule_child(*args):
    # The real 15-position contract; only the branch horizon is shortened.
    from experiments.exp12 import exp3_pilot2_runner as runner

    with (
        patch.object(runner, "FROZEN_GRADIENT_INTERVAL", 6),
        patch.object(runner, "RETURN_MARKERS", (4, 8)),
    ):
        _original_child(*args)


def _five_assay(tmp_path, name, processes, monkeypatch):
    from experiments.exp12 import exp3_pilot2_runner as runner
    from experiments.exp12 import exp3_pilot2_unified as unified
    from experiments.exp12.exp3_pilot2_unified_contract import PROTOCOL_V2
    from infra.nrp import exp3_pilot2_profile as profile
    from tests.test_exp3_pilot2_unified_integration import rows, shadow_rows

    out = tmp_path / name
    opts = dict(horizon=8, save_every=10)
    monkeypatch.setenv("PILOT2_PROCESSES", str(processes))
    original = parallel.run_parallel
    with (
        patch.object(runner, "FROZEN_GRADIENT_INTERVAL", 6),
        patch.object(runner, "RETURN_MARKERS", (4, 8)),
        patch.object(parallel, "_child", _real_schedule_child),
        patch.object(parallel, "run_parallel", lambda *a, **k: original(*a, **k, **opts)),
        # The parallel path passes the options itself; patch the serial path only.
        patch.object(runner, "run_parent", (lambda *a, **k: run_parent(*a, **k, **opts))
                     if processes == 1 else run_parent),
    ):
        ref = profile.fixture(out / "reference", "humanoid-run")
        ref.update_budget = 15
        ref.checks = ref.probes = list(range(1, 16))
        try:
            assert unified.run_longitudinal(
                ref, out, source_commit=ref.source_commit, stop=lambda: False,
                wandb_entity=None, protocol=PROTOCOL_V2)
            return rows(out), shadow_rows(out), training_fingerprint(ref)
        finally:
            ref.trainer.close()
            f.wandb.finish()


def test_five_assay_serial_matches_parallel(tmp_path, monkeypatch):
    serial = _five_assay(tmp_path, "serial", 1, monkeypatch)
    assert len(serial[0]) == 50
    assert _five_assay(tmp_path, "parallel", 4, monkeypatch) == serial


def test_shards_cover_every_group_once():
    for count, shards in parallel.SHARDS.items():
        assert len(shards) == count
        assert sorted(g for shard in shards for g in shard) == list(range(10))
    groups = list(range(10))
    assert parallel.partition(groups, 5) == [groups[i::5] for i in range(5)]
