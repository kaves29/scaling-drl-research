"""Matched pairs under early termination (MATCHED_PAIR_END).

Myo tasks can terminate after the first of two repeated simulator steps, giving
a one-raw-step interaction. After the first update the two members of a matched
pair act differently, so their raw-step counts drift while their interactions
stay in lockstep. The pair ends when its first member reaches the horizon.
"""
import json
from unittest.mock import patch

import pytest

from experiments.exp12 import exp3_pilot2_parallel as parallel
from experiments.exp12 import exp3_pilot2_runner as runner
from experiments.exp12 import exp3_pilot2_unified_aggregate as aggregate
from experiments.exp12.exp3_pilot2_journal import BranchJournal
from infra.nrp.exp3_pilot2_profile import fixture, f
from tests.test_exp3_pilot2_warmup import _canonical

MATCHED = [runner._group_list()[8], runner._group_list()[9]]


def _reference(tmp_path, env, seed, monkeypatch):
    # Branch seeds derive from the parent identity; salt it to vary the branch seed.
    if seed != 1:
        derive = runner._seed
        monkeypatch.setattr(runner, "_seed", lambda *parts: derive(*parts, str(seed)))
    ref = fixture(tmp_path / "reference", env)
    ref.trainer.update_step = 66001
    binding = dict(source_commit="fixture", parent=ref.parent, checkpoint_sha256="test",
                   heldout_sha256=ref.heldout_sha)
    return ref, binding


def _journals(root):
    out = {}
    for pointer in sorted(root.glob("*/LATEST.json")):
        journal = BranchJournal(pointer.parent, json.loads(pointer.read_text())["binding"])
        out[pointer.parent.name] = (journal.restore(), list(journal.rows()))
    return out


def _check_pair(state, rows, horizon):
    assert state["complete"]
    raws = [b["raw"] for b in state["branches"]]
    assert max(raws) == horizon and min(raws) > 0
    assert len({b["interactions"] for b in state["branches"]}) == 1
    assert len({b["ticks"] for b in state["branches"]}) == 1
    for name in {r["branch"] for r in rows}:
        final = [r for r in rows if r["branch"] == name][-1]
        assert "return_marker" in final
        assert final.get("pair_end", False) == (final["raw_steps"] < horizon)
    return raws


@pytest.mark.parametrize("env,horizon,seed", [
    ("myo-pen-twirl", 256, 1), ("myo-pen-twirl", 160, 2), ("myo-key-turn", 256, 2), ("myo-key-turn", 192, 1)])
def test_myo_matched_pairs_complete(tmp_path, monkeypatch, env, horizon, seed):
    monkeypatch.setattr(runner, "RETURN_MARKERS", (horizon // 2, horizon))
    ref, binding = _reference(tmp_path, env, seed, monkeypatch)
    try:
        assert runner.run_parent(ref, binding, tmp_path / "out", wandb_entity=None,
                                 horizon=horizon, save_every=1000, groups=MATCHED)
        journals = _journals(tmp_path / "out")
        assert len(journals) == 2
        drift = [_check_pair(state, rows, horizon) for state, rows in journals.values()]
        if (env, horizon, seed) == ("myo-pen-twirl", 256, 1):
            # The case that raised "diverged at horizon" before MATCHED_PAIR_END.
            assert any(len(set(raws)) == 2 for raws in drift)
    finally:
        ref.trainer.close()
        f.wandb.finish()


def test_pen_matched_pair_resume_inside_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RETURN_MARKERS", (128, 256))
    ref, binding = _reference(tmp_path, "myo-pen-twirl", 1, monkeypatch)
    opts = dict(wandb_entity=None, horizon=256, save_every=1, groups=MATCHED[:1])
    try:
        assert runner.run_parent(ref, binding, tmp_path / "once", **opts)
        calls = iter(range(10 ** 6))
        stop = lambda: next(calls) == 100  # inside the pair, after the first updates
        assert not runner.run_parent(ref, binding, tmp_path / "twice", checkpoint_requested=stop, **opts)
        assert runner.run_parent(ref, binding, tmp_path / "twice", **opts)
        once, twice = _journals(tmp_path / "once"), _journals(tmp_path / "twice")
        assert {k: (_canonical(s["branches"]), r) for k, (s, r) in once.items()} == \
               {k: (_canonical(s["branches"]), r) for k, (s, r) in twice.items()}
    finally:
        ref.trainer.close()
        f.wandb.finish()


_original_child = parallel._child


def _pen_child(*args):
    with patch.object(runner, "RETURN_MARKERS", (64, 128)):
        _original_child(*args)


def test_pen_all_groups_serial_matches_four_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RETURN_MARKERS", (64, 128))
    ref, binding = _reference(tmp_path, "myo-pen-twirl", 1, monkeypatch)  # spawned children use the unsalted seed
    ref.cfg.buffer.min_length = 32
    # Aggregator identity fields; without a protocol they do not change the run.
    binding.update(checkpoint_index=1, offline_critic_updates=1, critic_update_budget=2, normalized_progress=.5)
    opts = dict(wandb_entity=None, horizon=128, save_every=10, checkpoint_requested=lambda: False)
    try:
        assert runner.run_parent(ref, binding, tmp_path / "serial", **opts)
        with patch.object(parallel, "_child", _pen_child):
            assert parallel.run_parallel(ref, binding, tmp_path / "par", processes=4, **opts)
        serial, par = _journals(tmp_path / "serial"), _journals(tmp_path / "par")
        assert len(serial) == 10
        assert {k: (_canonical(s["branches"]), r) for k, (s, r) in serial.items()} == \
               {k: (_canonical(s["branches"]), r) for k, (s, r) in par.items()}
        assert any(r.get("pair_end") for _, rows in serial.values() for r in rows)
        monkeypatch.setattr(aggregate, "RETURN_MARKERS", (64, 128))
        _, values = aggregate.checkpoint_markers(tmp_path / "serial", ref.parent, 1,
                                                 dict(source_commit="fixture", protocol=None))
        assert all(len(v) == 12 for v in values.values())  # pair-end markers count at the horizon
    finally:
        ref.trainer.close()
        f.wandb.finish()
