"""The shared job pool of Exp3 Pilot 3, run as real processes on made-up tasks."""

import collections
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest

MAIN = Path(__file__).resolve().parents[1]
FIRST = "dog-run_seed3_reference_small"

# Stands in for the real test program: same arguments, result layout and file names.
FAKE_TASK = """
import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
for name in ("stage", "run-dir", "exp2-commit", "results", "workers"):
    p.add_argument("--" + name)
a = p.parse_args()
name = Path(a.run_dir).name
knobs = json.loads(Path("knobs.json").read_text())
def trace(event):
    with open("trace.jsonl", "a") as f:
        f.write(json.dumps([event, name, a.stage, time.time(), os.getppid(), a.workers,
                            os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"]]) + "\\n")
trace("start")
time.sleep(knobs["seconds"].get(name + "." + a.stage, knobs["seconds"]["default"]))
if [name, a.stage] in knobs["broken"]:
    sys.exit("broken on purpose")
env, seed, reference = name.split("_", 2)
bad = name in knobs["bad_claim"]
result = {
    "screen": {"usable": name not in knobs["unusable"],
               "returns": {"parent_noisy": [1000.0]}},
    "a": {"clear": True, "real_gain": {"0.5": {"gain": 10.0}},
          "claimed_gain": {"0.5": {"small": 5.0, "large": 9.0} if bad
                           else {"small": 9.0, "large": 5.0}},
          "spread": {"small": 1.0, "large": 1.0}},
    "b": {"returns": {f"arm{i}_noisy": [v] for i, v in
                      enumerate([1000.0, 900.0, 600.0, 840.0, 660.0, 650.0])}},
}[a.stage]
out = Path(a.results) / name
out.mkdir(parents=True, exist_ok=True)
(out / f"{a.stage}.json").write_text(json.dumps({
    "identity": {"environment": env, "seed": int(seed[4:]), "reference_regime": reference},
    "source": {"pilot_commit": "pin", "exp2_commit": a.exp2_commit},
    "budget": {}, "provenance": {}, "result": result}))
trace("end")
"""


class Study:
    """A copy of the pool and the real gate beside the made-up task program."""

    def __init__(self, root):
        self.root, self.results = root, root / "results"
        package = root / "main" / "experiments" / "exp12"
        for folder in (package, root / "main" / "utils", root / "main" / "scripts"):
            folder.mkdir(parents=True)
        for file in (
            "scripts/exp3_pilot3_pool.py",
            "experiments/exp12/exp3_pilot3_gates.py",
            "utils/atomic_io.py",
        ):
            shutil.copy(MAIN / file, root / "main" / file)
        (package / "exp3_pilot3_tests.py").write_text(FAKE_TASK)
        self.knobs = dict(
            seconds={"default": 0.1}, broken=[], bad_claim=[], unusable=[]
        )
        self.parents = {
            stage: [
                f"{env}_seed{seed}_reference_{size}"
                for env in envs
                for seed in (3, 4, 5)
                for size in ("small", "large")
            ]
            for stage, envs in (
                (1, ("dog-run", "humanoid-run")),
                (2, ("myo-key-turn", "myo-pen-twirl")),
            )
        }
        for name in self.parents[1] + self.parents[2]:
            (root / "exp2" / name).mkdir(parents=True)
            (root / "exp2" / name / "analysis.json").write_text("{}")

    def start(self, *extra, stage=1, commit="pin"):
        (self.root / "main" / "knobs.json").write_text(json.dumps(self.knobs))
        command = [sys.executable, "scripts/exp3_pilot3_pool.py"]
        command += ["--exp2-results", self.root / "exp2", "--results", self.results]
        command += ["--source-commit", commit, "--exp2-commit", "exp2"]
        command += ["--stage", str(stage), "--cores", "16", *extra]
        return subprocess.Popen(
            list(map(str, command)),
            cwd=self.root / "main",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def run(self, *extra, **kwargs):
        job = self.start(*extra, **kwargs)
        output = job.communicate(timeout=90)[0]
        return job.returncode, output

    def trace(self, event="start"):
        path = self.root / "main" / "trace.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        return [row[1:] for row in map(json.loads, lines) if row[0] == event]

    def started(self, test):
        return [row[0] for row in self.trace() if row[1] == test]

    def claim(self, name, test, number=1, age=0.0):
        path = self.results / "claims" / f"{name}.{test}" / str(number)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        os.utime(path, (time.time() - age,) * 2)

    def wait_for(self, count):
        deadline = time.time() + 30
        while len(self.trace()) < count:
            assert time.time() < deadline, "the made-up task did not start"
            time.sleep(0.05)


@pytest.fixture
def study(tmp_path):
    return Study(tmp_path)


def test_three_jobs_at_once_run_every_task_exactly_once(study):
    jobs = [study.start("--slots", "screen=2", "a=2", "b=2") for _ in range(3)]
    outputs = [job.communicate(timeout=90)[0] for job in jobs]
    assert [job.returncode for job in jobs] == [0, 0, 0], outputs
    counts = collections.Counter((row[0], row[1]) for row in study.trace())
    assert set(counts.values()) == {1} and len(counts) == 36
    decision = json.loads(
        (study.results / "parents" / "decision_stage_1.json").read_text()
    )
    assert decision["decision"] == "CLEAR PASS"
    # Test A waits for every screen, Test B for every Test A result.
    end = lambda test: max(row[2] for row in study.trace("end") if row[1] == test)
    begin = lambda test: min(row[2] for row in study.trace() if row[1] == test)
    assert end("screen") <= begin("a") and end("a") <= begin("b")
    again, output = study.run()
    assert (again, len(study.trace())) == (0, 36), output


def test_slots_bound_what_runs_together_and_share_cores_and_memory(study):
    study.knobs["seconds"]["default"] = 0.6
    study.run("--tests", "screen", "--slots", "screen=3:7")
    events = sorted(
        [(r[2], 1) for r in study.trace()] + [(r[2], -1) for r in study.trace("end")]
    )
    running = [sum(e[1] for e in events[: i + 1]) for i in range(len(events))]
    assert max(running) == 3
    assert {(r[4], r[5]) for r in study.trace()} == {("7", "0.300")}
    study.run("--tests", "a", "--slots", "a=4")
    assert {r[4] for r in study.trace() if r[1] == "a"} == {"4"}


def test_job_exits_at_once_when_everything_is_taken(study):
    for name in study.parents[1]:
        study.claim(name, "screen")
    began = time.time()
    code, output = study.run()
    assert (code, study.trace()) == (0, []), output
    assert time.time() - began < 5
    assert "nothing to claim" in output


def test_pool_starts_without_heavy_imports():
    code = "import sys, scripts.exp3_pilot3_pool; print('jax' in sys.modules or 'numpy' in sys.modules)"
    output = subprocess.check_output([sys.executable, "-c", code], cwd=MAIN, text=True)
    assert output.strip() == "False"


def test_only_a_stale_claim_is_taken_over(study):
    study.claim(study.parents[1][0], "screen", age=3600)
    study.claim(study.parents[1][1], "screen", age=60)
    study.run("--tests", "screen")
    assert study.parents[1][0] in study.started("screen")
    assert study.parents[1][1] not in study.started("screen")
    assert (study.results / "claims" / f"{FIRST}.screen" / "2").exists()


def test_two_jobs_cannot_both_take_over(study):
    for name in study.parents[1]:
        study.claim(name, "screen", age=3600)
    jobs = [study.start("--tests", "screen") for _ in range(3)]
    for job in jobs:
        job.communicate(timeout=90)
    assert sorted(study.started("screen")) == sorted(study.parents[1])


def test_job_stops_its_task_when_another_job_took_it_over(study):
    study.knobs["seconds"]["default"] = 60
    job = study.start("--tests", "screen", "--parents", FIRST)
    study.wait_for(1)
    study.claim(FIRST, "screen", number=2)
    output = job.communicate(timeout=20)[0]
    assert "lost" in output
    assert not (study.results / "claims" / f"{FIRST}.screen" / "1.failed").exists()


def test_failed_task_is_reported_and_given_up_after_three_attempts(study):
    study.knobs["broken"] = [[FIRST, "screen"]]
    for attempt in (1, 2, 3, 3):
        code, output = study.run("--tests", "screen")
        assert study.started("screen").count(FIRST) == attempt
        assert code == 1 and f"{FIRST} screen" in output
    assert "given up" in output
    assert len(set(study.started("screen"))) == 12


def test_a_job_that_keeps_failing_leaves_the_rest_to_others(study):
    study.knobs["broken"] = [[name, "screen"] for name in study.parents[1]]
    code, _ = study.run("--tests", "screen", "--slots", "screen=1")
    assert (code, len(study.trace())) == (1, 3)


def test_cancelled_job_frees_its_task_at_once(study):
    study.knobs["seconds"]["default"] = 60
    job = study.start("--tests", "screen", "--parents", FIRST)
    study.wait_for(1)
    job.send_signal(signal.SIGTERM)
    job.communicate(timeout=20)
    study.knobs["seconds"]["default"] = 0.1
    code, output = study.run("--tests", "screen", "--parents", FIRST)
    assert code == 0, output
    assert [r[0] for r in study.trace("end")] == [FIRST]  # the first run was killed


@pytest.mark.parametrize("bad, released", [(4, 12), (5, 0)])
def test_test_b_is_released_by_the_gate(study, bad, released):
    study.knobs["bad_claim"] = study.parents[1][:bad]
    code, output = study.run("--slots", "screen=8", "a=8", "b=8")
    assert code == 0, output
    assert len(study.started("a")) == 12
    assert len(study.started("b")) == released


def test_early_release_starts_test_b_after_its_own_test_a(study):
    slow = study.parents[1][-1]
    study.knobs["seconds"][f"{slow}.a"] = 6
    study.run("--release-b-early", "--slots", "screen=8", "a=8", "b=8")
    ends = {(r[0], r[1]): r[2] for r in study.trace("end")}
    starts = {(r[0], r[1]): r[2] for r in study.trace()}
    assert len(study.started("b")) == 12
    assert all(starts[n, "b"] >= ends[n, "a"] for n in study.parents[1])
    assert starts[FIRST, "b"] < ends[slow, "a"]


def test_early_release_still_obeys_a_stop(study):
    study.knobs["bad_claim"] = study.parents[1]
    study.run("--tests", "screen", "a")
    study.run("--release-b-early")
    assert study.started("b") == []


def test_unusable_parent_holds_back_test_a(study):
    study.knobs["unusable"] = [FIRST]
    code, output = study.run()
    assert study.started("a") == []
    assert code == 1 and "next seed" in output and FIRST in output


def test_unfinished_exp2_runs_are_not_claimed(study):
    (study.root / "exp2" / FIRST / "analysis.json").unlink()
    study.run()
    assert len(study.started("screen")) == 11 and study.started("a") == []


def test_another_commit_is_refused(study):
    study.run("--tests", "screen")
    code, output = study.run(commit="other")
    assert code != 0 and "another commit" in output
    assert study.started("a") == []


def test_stage_two_needs_the_stage_one_result(study):
    code, output = study.run(stage=2)
    assert code != 0 and study.trace() == [], output
    study.run("--slots", "screen=8", "a=8", "b=8")
    missing = study.parents[2][0]
    (study.root / "exp2" / missing / "analysis.json").unlink()
    study.run("--slots", "screen=8", "a=8", "b=8", stage=2)
    # After a clear pass each seed runs once both of its references are ready.
    assert len(set(study.started("b")) & set(study.parents[2])) == 10
    (study.root / "exp2" / missing / "analysis.json").write_text("{}")
    study.run("--slots", "screen=8", "a=8", "b=8", stage=2)
    final = json.loads(
        (study.results / "parents" / "decision_stage_final.json").read_text()
    )
    assert (final["decision"], final["parents"]) == ("GO", 24)


def test_stage_two_waits_for_all_parents_after_a_partial_result(study):
    study.knobs["bad_claim"] = study.parents[1][:3]
    study.run("--slots", "screen=8", "a=8", "b=8")
    missing = study.root / "exp2" / study.parents[2][0] / "analysis.json"
    missing.unlink()
    study.run(stage=2)
    assert not set(study.started("screen")) & set(study.parents[2])


def test_status_lists_every_task_and_starts_nothing(study):
    study.claim(FIRST, "screen")
    code, output = study.run("--status")
    assert (code, study.trace()) == (0, [])
    assert f"{FIRST} screen: running" in output


@pytest.mark.parametrize("gpu", [True, False])
def test_launcher_runs_the_pool_and_frees_tasks_when_time_runs_out(study, gpu):
    launcher = MAIN / "infra" / "delta" / "exp3_pilot3.sbatch"
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(study.root)]
    study.knobs["seconds"]["default"] = 60
    (study.root / "main" / "knobs.json").write_text(json.dumps(study.knobs))
    for command in (["init", "-q"], ["add", "main"], ["commit", "-qm", "x"]):
        subprocess.run([*git, *command], check=True)
    sha = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    tools = study.root / "tools"
    tools.mkdir()
    (tools / "nvidia-smi").write_text(
        "#!/bin/bash\n" + ("echo 50\n" if gpu else "exit 9\n")
    )
    (tools / "nvidia-smi").chmod(0o755)
    arguments = [study.root, sys.executable, study.root / "exp2", study.results]
    environment = {**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"}
    launch = lambda commit, *tests: subprocess.Popen(
        [
            "bash",
            launcher,
            *arguments,
            commit,
            "exp2",
            "--stage",
            "1",
            "--parents",
            FIRST,
            *tests,
        ],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    refused = launch("0" * 40)
    assert "Unexpected" in refused.communicate(timeout=20)[0]
    assert refused.returncode == 2
    if not gpu:  # critics must never fall back to the CPU unnoticed
        everything = launch(sha)
        assert "needs a GPU" in everything.communicate(timeout=20)[0]
        assert everything.returncode == 2 and study.trace() == []
    job = launch(sha, "--tests", "screen")
    study.wait_for(1)
    job.send_signal(signal.SIGTERM)  # Slurm's warning reaches the batch process
    job.communicate(timeout=20)
    assert (study.results / "claims" / f"{FIRST}.screen" / "1.stopped").exists()
    assert (study.results / "logs" / "gpu_local.csv").exists() == gpu
