"""Fail closed on malformed qualification inputs and incorrect pod sizing."""

from pathlib import Path

import pytest
import yaml

from infra.nrp.exp3_pilot2_spot import digest_rows
from experiments.exp12.exp3_pilot2_unified_contract import WORKERS_PER_GPU


def test_streamed_digest_uses_order_and_values():
    a, b = {"scale": 0.5}, {"scale": 1.0}
    assert digest_rows([a, b]) != digest_rows([b, a])
    assert digest_rows([a, b]) != digest_rows([a, {"scale": 1.0000000000000002}])
    with pytest.raises(ValueError):
        digest_rows([])
    with pytest.raises(ValueError):
        digest_rows([{"scale": float("nan")}])


def test_candidate_resources():
    path = Path(__file__).parents[1] / "infra/nrp/exp3_pilot2_l40.patch.yaml"
    pod = yaml.safe_load(path.read_text())["spec"]["template"]["spec"]
    assert "nvidia.com/gpu.memory" in str(pod["affinity"])
    (container,) = pod["containers"]
    assert container["name"] == "pilot"
    resources = container["resources"]
    assert (
        resources["requests"]
        == resources["limits"]
        == {
            "cpu": "12",
            "memory": "64Gi",
            "ephemeral-storage": "20Gi",
            "nvidia.com/gpu": 1,
        }
    )
    assert WORKERS_PER_GPU == 2


def test_memory_and_cpu_budget_includes_resident_parent():
    from infra.nrp.exp3_pilot2_resources import layout

    assert layout(46000, 24, 4)[:2] == (4, 1)
    assert layout(32000, 18, 4)[:2] == (3, 1)
    assert layout(24000, 12, 4)[:2] == (2, 1)
    assert layout(46000, 24, 4, 4)[:2] == (1, 4)
    assert layout(32000, 18, 3, 4)[:2] == (1, 3)
    assert layout(24000, 12, 2, 4)[:2] == (1, 2)
    with pytest.raises(ValueError):
        layout(18000, 12, 2, 4)


def test_group_health_survives_restart(tmp_path, monkeypatch):
    from experiments.exp12.exp3_pilot2_journal import BranchJournal

    monkeypatch.setenv("PILOT2_HARDWARE", '[{"name":"test","total_mib":24000}]')
    for reason, scale in [("invalid_kl", 0), ("match_tolerance", 0), (None, 0.4)]:
        journal = BranchJournal(tmp_path, {})
        journal.save({}, [dict(updates=[dict(skip_reason=reason, scale=scale)])])
    assert journal.entry["health"] == dict(updates=3, invalid=1, skipped=2,
        zero=2, scaled=1, invalid_fraction=1/3, flagged=True)
    assert journal.entry["hardware"][0]["total_mib"] == 24000


def test_spot_monitor_and_peer_comparison(tmp_path, monkeypatch):
    from argparse import Namespace
    from infra.nrp import exp3_pilot2_spot as spot
    import json

    with spot.monitor(lambda: [dict(name="test", used_mib=123, utilization=77)]) as stats:
        pass
    assert stats["0"]["peak_used_mib"] == 123
    assert stats["0"]["mean_busy_pct"] == 77

    def stub(cmd, check):
        out = Path(cmd[6])
        out.mkdir()
        assert cmd[cmd.index("--protocol") + 1:cmd.index("--position") + 2] == [
            "exp3-pilot2-unified-v2-5assay", "--position", "4"]
        receipt = dict(binding={}, commit="fixture", records={}, training="a",
                       protocol="exp3-pilot2-unified-v2-5assay", position=4,
                       heldout="b", health={}, seconds=1, gpu=stats, processes=1)
        if out.name == "parallel":
            receipt.update(training="mismatch", processes=4)
        (out / "receipt.json").write_text(json.dumps(receipt))

    monkeypatch.setattr(spot.subprocess, "run", stub)
    with pytest.raises(ValueError, match="training"):
        spot.paired(Namespace(out=tmp_path / "pair", manifest=tmp_path / "m",
                    sha256="sha", environment="dog-run", regime="small", seed=1,
                    branch_processes=4, cpu_count=6, shared_prefix=False,
                    protocol="exp3-pilot2-unified-v2-5assay", position=4))
