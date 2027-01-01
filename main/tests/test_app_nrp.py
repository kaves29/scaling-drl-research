import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "app" / "nrp"))
import render  # noqa: E402


def test_render():
    for kind, (script, pods, gpus, *_) in render.KINDS.items():
        job = yaml.safe_load(render.render(kind, "abc", "pvc", ["NVIDIA-L40"] if gpus else [], "ns", "me", run="some_run"))
        assert job["spec"]["parallelism"] == pods
        assert job["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == gpus
        assert (Path(render.__file__).parent / script).exists()


def test_packing_and_pods_can_be_set_for_one_job():
    job = yaml.safe_load(render.render("exp1_symmetric", "abc", "pvc", ["NVIDIA-A10"], "ns", "me", 9, "D4W1536=1"))
    env = {e["name"]: e.get("value") for e in job["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert job["spec"]["parallelism"] == 9
    show = 'source scripts/app/nrp/packing.sh; echo "$CRITIC_WORKERS"'
    main = Path(render.__file__).resolve().parents[3]
    run = lambda value: subprocess.run(
        ["bash", "-c", show], cwd=main, env={"CRITIC_WORKERS": value}, capture_output=True, text=True
    ).stdout.strip()
    assert run(env["CRITIC_WORKERS"]) == "D4W1536=1"
    assert run("") == "D2W512=7 D4W1024=5 D4W1536=3"  # without the option nothing changes
