import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "app" / "nrp"))
import render  # noqa: E402


def test_render():
    for kind, (script, pods, gpus, *_) in render.KINDS.items():
        job = yaml.safe_load(render.render(kind, "abc", "pvc", ["NVIDIA-L40"] if gpus else [], "ns", "me"))
        assert job["spec"]["parallelism"] == pods
        assert job["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == gpus
        assert (Path(render.__file__).parent / script).exists()
