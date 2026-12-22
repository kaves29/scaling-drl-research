import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "app" / "nrp"))
import choose  # noqa: E402
import render  # noqa: E402


def row(critic, seeds, hours, used, workers=None):
    out = {"critic": critic, "seeds": seeds, "gpu_hours_per_run": hours, "gpu_memory_used_gb": used,
           "gpu_memory_total_gb": 48.0}
    return out if workers is None else {**out, "workers": workers}


def test_packing_choice():
    table = [row("D2W512", 1, 4.0, 3), row("D2W512", 5, 2.0, 10), row("D2W512", 10, 1.0, 45),  # 45 GB: too full
             row("D2W512", 5, 3.0, 40, workers=2), row("D2W512", 5, 10.0, 40, workers=4)]
    assert choose.best_k(table)["D2W512"]["seeds"] == 5
    assert choose.workers(table, 48.0) == 2  # 3.0/2 < 2.0 < 10/4
    assert choose.workers(table, 12.0) == 1  # only one 10 GB process fits


def test_render():
    for kind, (script, pods, gpus, *_) in render.KINDS.items():
        job = yaml.safe_load(render.render(kind, "abc", "pvc", ["NVIDIA-L40"] if gpus else [], "ns", "me"))
        assert job["spec"]["parallelism"] == pods
        assert job["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == gpus
        assert (Path(render.__file__).parent / script).exists()
