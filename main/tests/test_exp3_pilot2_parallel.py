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
