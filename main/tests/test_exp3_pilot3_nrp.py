"""The NRP Jobs of Exp3 Pilot 3 and the list of parent files to copy."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

from infra.nrp import exp3_pilot3 as nrp

MAIN = Path(__file__).resolve().parents[1]
SHA = "0123456789" * 4


def job(wave, **options):
    return yaml.safe_load(nrp.render(wave, SHA, "ns", **options))


def rules(wave):
    pod = job(wave)["spec"]["template"]["spec"]
    node = pod["affinity"]["nodeAffinity"]
    terms = node["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
    return {r["key"]: r.get("values") for r in terms[0]["matchExpressions"]}


@pytest.mark.parametrize("wave", nrp.WAVES)
def test_job_is_complete_and_its_script_parses(wave):
    pod = job(wave)["spec"]["template"]["spec"]
    container = pod["containers"][0]
    script = container["args"][0]
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert ("nvidia.com/gpu" in container["resources"]["limits"]) == (wave in "ab")
    assert "sleep" not in script  # not allowed in NRP Jobs
    assert set(rules(wave)["kubernetes.io/hostname"]) == set(nrp.BAD_NODES)
    regions = nrp.US if wave in "ab" else ["us-west"]
    assert rules(wave)["topology.kubernetes.io/region"] == regions
    if wave != "copy":
        assert f"--stage 1 --tests {wave} " in script and script.count(SHA) >= 3


def test_screen_and_test_b_are_bound_to_one_cpu_model():
    cpu = lambda wave: {k: v for k, v in rules(wave).items() if k.startswith(nrp.CPU_LABEL)}
    assert cpu("screen") == cpu("b") and len(cpu("b")) == 3
    assert cpu("a") == {}


def test_gpu_waves_stop_at_the_start_cap(tmp_path):
    text = lambda wave: job(wave)["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert "start_" not in text("screen")
    head = text("a").split("export DEBIAN")[0].replace(nrp.ROOT, str(tmp_path))
    start = lambda name: subprocess.run(
        ["bash", "-c", head], env={**os.environ, "POD_NAME": name}, stderr=subprocess.PIPE
    ).returncode
    pods = [f"exp3-pilot3-a-{i}-abcde" for i in range(nrp.MAX_STARTS + 1)]
    start("exp3-pilot3-b-0-abcde")  # the other wave has its own budget
    assert [start(pod) for pod in pods] == [0] * nrp.MAX_STARTS + [2]


def test_trial_takes_chosen_parents_and_pods():
    trial = job("a", parents=["one", "two"], pods=1, suffix="trial")
    assert trial["metadata"]["name"] == "exp3-pilot3-a-trial"
    assert trial["spec"]["completions"] == trial["spec"]["parallelism"] == 1
    script = trial["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert script.rstrip().endswith("--slots a=$slots --parents one two")


@pytest.mark.skipif(not shutil.which("sha256sum"), reason="needs sha256sum")
def test_copy_lists_the_latest_state_only_and_sends_the_list_last(tmp_path):
    exp2, lists = tmp_path / "exp2", tmp_path / "lists"
    names = ["analysis.json", "official_protocol.json", "state/step_old/meta.pkl"]
    names += ["official/raw_01000000/metrics.json", "state/step_new/agent_ckpt/d/0"]
    names += ["state/step_new/online_exp2_manifest.json", "wandb/large.log"]
    for environment in ("dog-run", "humanoid-run"):
        for seed in (3, 4, 5):
            for size in ("small", "large"):
                run = exp2 / f"{environment}_seed{seed}_reference_{size}"
                for name in names:
                    (run / name).parent.mkdir(parents=True, exist_ok=True)
                    (run / name).write_text(f"{run.name} {name}")
                (run / "state" / "LATEST").write_text("step_new\n")
    script = ["bash", str(MAIN / "infra/nrp/copy_exp3_parents.sh")]
    subprocess.run([*script, "list", exp2, lists], check=True)
    listed = (lists / "parents.sha256").read_text()
    assert len(listed.splitlines()) == 12 * 6
    assert "step_old" not in listed and "wandb" not in listed
    subprocess.run(
        ["sha256sum", "-c", lists / "parents.sha256"],
        cwd=exp2,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    globus = tmp_path / "tools" / "globus"
    globus.parent.mkdir()
    globus.write_text(f"#!/bin/bash\ncat > {tmp_path}/batch\n")
    globus.chmod(0o755)
    path = {**os.environ, "PATH": f"{globus.parent}:{os.environ['PATH']}"}
    subprocess.run([*script, "send", exp2, lists, "D", "N", "/to"], env=path, check=True)
    batch = (tmp_path / "batch").read_text().splitlines()
    first = "dog-run_seed3_reference_large/analysis.json"
    assert batch[0] == f'"{exp2}/{first}" "/to/{first}"'
    assert len(batch) == 73 and batch[-1].endswith('"/to/parents.sha256"')
    (exp2 / "dog-run_seed4_reference_small" / "analysis.json").unlink()
    broken = subprocess.run([*script, "list", exp2, tmp_path / "again"])
    assert broken.returncode and not (tmp_path / "again" / "parents.sha256").exists()
