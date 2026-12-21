"""Known defect, owner decision pending: matched pairs under early termination.

Myo tasks can terminate after the first of two repeated simulator steps, giving
a one-raw-step interaction. After the first update the two members of a matched
pair act differently, so their raw-step counts drift while their interactions
stay in lockstep, and the pair stops at the horizon check. This characterization
test fails (alerting reviewers) once the pair semantics are changed.
"""
import pytest

from experiments.exp12 import exp3_pilot2_runner as runner
from infra.nrp.exp3_pilot2_profile import fixture, f


def test_pen_matched_pair_stops_on_raw_step_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "RETURN_MARKERS", (128, 256))
    ref = fixture(tmp_path / "reference", "myo-pen-twirl")
    ref.trainer.update_step = 66001
    binding = dict(source_commit="fixture", parent=ref.parent, checkpoint_sha256="test",
                   heldout_sha256=ref.heldout_sha)
    try:
        with pytest.raises(ValueError, match="diverged at horizon"):
            runner.run_parent(ref, binding, tmp_path / "out", wandb_entity=None,
                              horizon=256, save_every=1000,
                              groups=[runner._group_list()[8]])
    finally:
        ref.trainer.close()
        f.wandb.finish()
