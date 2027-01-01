"""The NRP Jobs of Exp3 Pilot 4."""

from pathlib import Path
import subprocess
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infra/nrp"))
import exp3_pilot4 as nrp

SHA = "0123456789" * 4
DOG = "dog-run_seed3_reference_large"


def job(**options):
    return yaml.safe_load(nrp.render(SHA, "ns", **options))


def parts(made):
    pod = made["spec"]["template"]["spec"]
    node = pod["affinity"]["nodeAffinity"]
    terms = node["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
    rules = {r["key"]: r.get("values") for r in terms[0]["matchExpressions"]}
    container = pod["containers"][0]
    return container, container["args"][0], rules


def test_trial_job():
    made = job(tests=["screen", "a", "b"], parents=[DOG], suffix="trial")
    container, script, rules = parts(made)
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert made["metadata"]["name"] == "exp3-pilot4-screen-a-b-trial"
    assert f"--cores 8 --tests screen a b --parents {DOG}\n" in script
    assert rules["feature.node.kubernetes.io/cpu-model.id"] == ["49"]
    assert "NVIDIA-GeForce-RTX-2080-Ti" not in rules["nvidia.com/gpu.product"]
    assert container["resources"]["requests"]["memory"] == "24Gi"
    assert container["resources"]["limits"]["memory"] == "28Gi"


def test_all_parents_and_hand_task_memory():
    container, script, _ = parts(job(tests=["screen", "a"], pods=3))
    assert len(script.split("--parents ")[1].split()) == 24
    assert "heldout" not in script
    assert container["resources"]["requests"]["memory"] == "32Gi"


def test_gate_job_has_no_gpu():
    container, script, _ = parts(job(gate="a", pilot3_results="/data/p3/parents"))
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert "nvidia.com/gpu" not in container["resources"]["limits"]
    assert "--stage a --pilot3-results /data/p3/parents" in script


def test_missing_parent_file_stops_the_pod_before_any_work(tmp_path):
    _, script, _ = parts(job(tests=["b"], parents=[DOG]))
    check = script.split("results=")[0].replace("/exp2/", f"{tmp_path}/")
    state = tmp_path / DOG / "state"
    names = "online_exp2_manifest.json online_exp2.msgpack official_exp2.pkl "
    names += "buffer.npz obs_rms.pkl meta.pkl agent_ckpt"
    files = [state / "step_1" / name for name in names.split()]
    raw = tmp_path / DOG / "official/raw_01000000"
    files += [raw / "metrics.json", tmp_path / DOG / "analysis.json"]
    files += [tmp_path / DOG / "official_protocol.json"]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    (state / "LATEST").write_text("step_1\n")

    def run():
        return subprocess.run(["bash", "-c", check], capture_output=True, text=True)

    stopped = run()
    assert stopped.returncode == 2 and stopped.stdout.count("MISSING") == 1
    assert "heldout.npz" in stopped.stdout
    (raw / "heldout.npz").write_text("x")
    assert run().returncode == 0


def test_bad_requests_are_refused():
    with pytest.raises(SystemExit):
        job()
    with pytest.raises(SystemExit):
        job(tests=["a"], parents=["dog-run_seed1_reference_large"])
    with pytest.raises(SystemExit, match="pilot3"):
        job(gate="a")
    with pytest.raises(SystemExit, match="only go with --gate"):
        job(tests=["b"], results_sha=SHA)


def test_readers_can_use_newer_code_on_older_results():
    old = "f" * 40
    _, script, _ = parts(job(gate="b", results_sha=old))
    assert f"checkout -q --detach {SHA}" in script
    assert "exp3_pilot4_gates" in script and "results-ffffffff/parents" in script
    made = job(gate="b", results_sha=old, explore=True)
    assert made["metadata"]["name"] == "exp3-pilot4-explore-b"
    assert "exp3_pilot4_explore" in parts(made)[1]


@pytest.mark.parametrize("decision", ["PASS", "MIXED", "UNUSABLE", "KILL", None])
@pytest.mark.parametrize("opt_in", [False, True])
def test_stage_c_job_checks_the_stage_a_decision(tmp_path, decision, opt_in):
    _, script, _ = parts(job(tests=["c"], parents=[DOG], c_on_unusable_a=opt_in))
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    check = script[script.index("decision=$(") : script.index("export EXP3_POOL")]
    check = check.replace("/opt/env/bin/python", sys.executable)
    if decision:
        (tmp_path / "parents").mkdir()
        (tmp_path / "parents/decision_stage_a.json").write_text(
            f'{{"decision": "{decision}"}}'
        )
    command = f"results={tmp_path}\n{check}\necho go ${{EXP3_C_ON_UNUSABLE_A:-}}"
    ran = subprocess.run(["bash", "-euc", command], capture_output=True, text=True)
    allowed = {"PASS", "MIXED"} | ({"UNUSABLE"} if opt_in else set())
    assert (ran.returncode == 0) == (decision in allowed)
    assert ran.stdout.split() == ["go"] * (decision in allowed) + ["1"] * (
        opt_in and decision in allowed
    )
