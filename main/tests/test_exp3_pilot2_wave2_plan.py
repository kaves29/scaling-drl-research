"""Wave 2 inventory and queue binding tests (no GPU)."""
import hashlib
import json
from pathlib import Path

import pytest

from experiments.exp12.exp3_pilot2_design import PARENTS
from experiments.exp12 import exp3_pilot2_wave2_plan as plan


def parent(key):
    env, seed, regime = key
    return dict(environment=env, seed=seed,
                architecture={"small": "D2W512", "large": "D4W1536"}[regime])


def test_plan_excludes_wave1_and_blocks_hopper(tmp_path, monkeypatch):
    # Cover the same count as production while leaving all hopper parents out.
    covered = [k for k in PARENTS if k[0] != "hopper-hop"][:19]
    path = tmp_path / "wave1.json"
    path.write_text(json.dumps(dict(protocol="exp3-pilot2-restore-v1",
                                    receipts=[dict(parent=parent(k)) for k in covered])))
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    def admit(_, identity):
        k = (identity["environment"], identity["seed"], identity["reference_regime"].split("_")[1])
        return None, parent(k)
    monkeypatch.setattr(plan, "admit_parent", admit)
    doc = plan.make_plan(path, [manifest])
    assert len(doc["rows"]) == 11
    assert len(doc["unavailable"]) == 6
    assert {plan.parent_key(r["parent"]) for r in doc["rows"]}.isdisjoint(covered)
    assert all(r["run"].startswith("hopper-hop") for r in doc["unavailable"])
    assert doc["wave1_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_duplicate_wave1_rejected(tmp_path):
    path = tmp_path / "wave1.json"
    path.write_text(json.dumps(dict(protocol="exp3-pilot2-restore-v1",
                                    receipts=[dict(parent=parent(PARENTS[0]))] * 19)))
    with pytest.raises(ValueError, match="distinct"):
        plan.make_plan(path, [])


def test_plan_blocks_missing_manifest_row(tmp_path, monkeypatch):
    path = tmp_path / "wave1.json"
    covered = [k for k in PARENTS if k[0] != "hopper-hop"][:19]
    path.write_text(json.dumps(dict(protocol="exp3-pilot2-restore-v1",
                                    receipts=[dict(parent=parent(k)) for k in covered])))
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    def missing(*_):
        raise ValueError("missing parent")
    monkeypatch.setattr(plan, "admit_parent", missing)
    doc = plan.make_plan(path, [manifest])
    assert not doc["rows"]
    assert len(doc["unavailable"]) == 17
