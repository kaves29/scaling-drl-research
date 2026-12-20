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
    assert pod["nodeSelector"]["nvidia.com/gpu.product"] == "NVIDIA-L40"
    (container,) = pod["containers"]
    assert container["name"] == "pilot"
    resources = container["resources"]
    assert (
        resources["requests"]
        == resources["limits"]
        == {
            "cpu": "4",
            "memory": "64Gi",
            "ephemeral-storage": "20Gi",
            "nvidia.com/gpu": 1,
        }
    )
    assert WORKERS_PER_GPU == 2
