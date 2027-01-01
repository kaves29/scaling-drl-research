"""Application study: every study has exactly its runs, whatever the seed grouping."""

import importlib.util
import json
import os
from types import SimpleNamespace
import multiprocessing
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from application import config

spec = importlib.util.spec_from_file_location("app_manifest", Path(__file__).parents[1] / "scripts/app/manifest.py")
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)
PLAN = OmegaConf.to_container(OmegaConf.load(config.CONFIG_DIR / "app" / "studies.yaml"))


@pytest.mark.parametrize(
    "study,runs",
    [("exp1_obs", 450), ("oracle_obs", 150), ("pilot2_obs", 120), ("input_check", 12), ("exp1_symmetric", 50), ("map_check", 6), ("pilot3", 180), ("reward_sweep", 36), ("length_check", 20)],
)
@pytest.mark.parametrize("k", [1, 4])
def test_counts_and_uniqueness(study, runs, k):
    jobs = manifest.study_jobs(PLAN, study, {c: k for c in PLAN["seeds_per_process"]})
    found = [(tuple(j["overrides"][:-1]), s) for j in jobs for s in j["seeds"]]
    assert len(found) == len(set(found)) == runs == PLAN["studies"][study]["runs"]
    assert all(len(j["seeds"]) <= k for j in jobs)
    shards = [j for i in range(7) for j in jobs[i::7]]
    assert len(shards) == len(jobs)


def test_every_condition_composes_to_its_own_run():
    names, projects = set(), set()
    for study in PLAN["studies"]:
        if study in ("input_check", "exp1_symmetric"):  # parts of exp1_obs and oracle_obs on purpose
            continue
        for job in manifest.study_jobs(PLAN, study, {c: 10 for c in PLAN["seeds_per_process"]})[::7]:
            cfg = config.compose(job["config"], job["overrides"])
            assert list(cfg.seeds) == job["seeds"]
            for path in manifest.run_dirs(job):
                assert path not in names
                names.add(path)
            projects.add(cfg.project_name)
    assert projects == {
        "echocritic_app_official_exp1",
        "echocritic_app_pilot1_ledger",
        "echocritic_app_pilot2_aliasing",
        "echocritic_app_pilot3_critic_swap",
        "echocritic_app_dev",
    }


def test_experiment_1_and_the_pilots_share_every_other_setting():
    def settings(name, *overrides):
        cfg = config.as_dict(config.compose(name, overrides))
        return {
            k: v
            for k, v in cfg.items()
            if k not in ("project_name", "seed", "seeds", "history", "swap", "ledger", "agent")
        }

    base = settings("app/exp1")
    assert settings("app/pilot2") == base and settings("app/pilot1") == base
    changed = {k for k, v in settings("app/pilot3").items() if v != base[k]}
    assert changed == {
        "num_env_steps",
        "num_interaction_steps",
        "evaluation_per_interaction_step",
        "checkpoint",
        "buffer",
        "env",
    }


FAKE_RUN = """
import json, pathlib, sys, time
job = json.loads(sys.argv[1])
for path in map(pathlib.Path, job["runs"]):
    path.mkdir(parents=True, exist_ok=True)
    (path / "running").open("x").close()  # fails if another process trains this run
    with (path / "starts").open("a") as f:
        f.write("x")
time.sleep(0.05)
crash = job.get("crash", 0) >= len((path / "starts").read_text())
for path in map(pathlib.Path, job["runs"]):
    (path / "running").unlink()
    if not crash:
        (path / "DONE").touch()
sys.exit(crash)
"""


def fake_launch(job, locks):
    return subprocess.run(
        [sys.executable, "-c", FAKE_RUN, json.dumps(job)], pass_fds=[x.fileno() for x in locks]
    ).returncode


def pod(jobs):
    """One pod with two workers, in its own process."""
    failures = [0] * len(jobs)
    with ThreadPoolExecutor(2) as pool:
        for worker in [pool.submit(manifest.work, jobs, failures, fake_launch) for _ in range(2)]:
            worker.result()
    return failures


def test_pods_share_one_queue(tmp_path):
    run = lambda i: str(tmp_path / "project" / f"run{i}")
    jobs = [{"seeds": [i], "runs": [run(i)]} for i in range(12)]
    jobs[3]["crash"] = 1  # fails once, then works
    jobs[5]["crash"] = 99  # always fails
    regrouped = [{"seeds": [i, i + 1], "runs": [run(i), run(i + 1)]} for i in range(6, 12, 2)]
    pods = [
        multiprocessing.get_context("fork").Process(target=pod, args=(x,)) for x in (jobs, jobs, jobs[:6] + regrouped)
    ]
    [p.start() for p in pods]
    [p.join(60) for p in pods]
    assert [p.exitcode for p in pods] == [0, 0, 0]
    starts = [len((Path(run(i)) / "starts").read_text()) for i in range(12)]
    assert starts[3] == 2 and 3 <= starts[5] <= 9
    assert all((Path(run(i)) / "DONE").exists() for i in range(12) if i != 5)
    assert all(n == 1 for i, n in enumerate(starts) if i < 6 and i not in (3, 5))
    failed = (tmp_path / "project/_claims/run5.failures.jsonl").read_text().splitlines()
    assert len(failed) == starts[5] and json.loads(failed[0])["exit"] == 1


def test_a_claim_ends_with_the_processes_that_hold_it(tmp_path):
    job = {"seeds": [1], "runs": [str(tmp_path / "project" / "run1")]}
    locks = manifest.claim(job)
    assert manifest.claim(job) is None
    child = subprocess.Popen(["sleep", "60"], pass_fds=[x.fileno() for x in locks])
    manifest.release(locks)  # the worker is gone, its training process is not
    assert manifest.claim(job) is None
    child.kill()
    child.wait()
    assert manifest.claim(job) is not None


def test_critic_workers_run_one_size_at_a_time(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs.jsonl"
    jobs.write_text("".join(json.dumps({"critic": c, "n": i}) + "\n" for i, c in enumerate(["L", "S", None, "S"])))
    seen = []
    monkeypatch.setattr(manifest, "work", lambda group, failures, alive: seen.append([j["n"] for j in group]))
    args = SimpleNamespace(jobs=[jobs], shard="0/1", workers=1, critic_workers=["S=3", "L=2"])
    with pytest.raises(SystemExit) as stop:
        manifest.run(args)
    assert stop.value.code == 0
    assert seen == [[1, 3]] * 3 + [[0]] * 2 + [[2]]


def test_out_of_memory_drops_workers_down_to_one(tmp_path):
    jobs = [{"seeds": [i], "runs": [str(tmp_path / "project" / f"run{i}")]} for i in range(4)]
    together, alive = [], ([3], threading.Lock())
    running = threading.Semaphore(1)  # a GPU that holds one process

    def start(job, locks):
        first = Path(job["runs"][0])
        fits = running.acquire(blocking=False)
        time.sleep(0.2)
        if not fits:
            with (first.parent / "_claims" / f"{first.name}.log").open("a") as log:
                log.write("jaxlib.XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory\n")
            return 1
        together.append(alive[0][0])
        first.mkdir(parents=True, exist_ok=True)
        (first / "DONE").touch()
        running.release()
        return 0

    failures = [0] * len(jobs)
    with ThreadPoolExecutor(3) as pool:
        for worker in [pool.submit(manifest.work, jobs, failures, start, alive) for _ in range(3)]:
            worker.result()
    assert all(manifest.complete(job) for job in jobs)
    assert failures == [0] * 4 and alive[0][0] == 0 and together[-1] == 1


def test_the_last_running_worker_does_not_retire(tmp_path):
    job = {"seeds": [1], "runs": [str(tmp_path / "project" / "run1")]}
    alive, calls = ([2], threading.Lock()), []
    manifest.work([], [], alive=alive)  # the other worker found nothing left and ended

    def start(job, locks):
        first = Path(job["runs"][0])
        calls.append(1)
        if len(calls) == 1:
            (first.parent / "_claims" / f"{first.name}.log").write_text("RESOURCE_EXHAUSTED")
            return 1
        first.mkdir(parents=True)
        (first / "DONE").touch()
        return 0

    manifest.work([job], [0], start, alive)
    assert len(calls) == 2 and manifest.complete(job)


def test_a_pod_without_a_gpu_stops_at_once(tmp_path):
    jobs = [{"seeds": [i], "runs": [str(tmp_path / "project" / f"run{i}")]} for i in range(3)]
    calls = []

    def start(job, locks):
        first = Path(job["runs"][0])
        calls.append(1)
        (first.parent / "_claims" / f"{first.name}.log").write_text("FAILED_PRECONDITION: No visible GPU devices.")
        return 1

    with pytest.raises(SystemExit, match="no GPU"):
        manifest.work(jobs, [0] * 3, start)
    assert len(calls) == 1 and manifest.claim(jobs[0]) is not None  # the run stays queued


def test_a_marker_holds_off_another_pod_until_it_is_stale(tmp_path, monkeypatch):
    job = {"seeds": [1], "runs": [str(tmp_path / "project" / "run1")]}
    other = tmp_path / "project" / "_claims" / "run1.alive"
    other.parent.mkdir(parents=True)
    other.write_text("another-pod")  # it runs the job; its flock does not reach this node
    assert manifest.claim(job) is None
    os.utime(other, (0, 0))  # that pod was killed long ago
    locks = manifest.claim(job)
    assert locks is not None and other.read_text() != "another-pod"
    manifest.unmark(job["runs"])
    manifest.release(locks)
    assert not other.exists()

    monkeypatch.setattr(manifest, "BEAT", 0.05)

    def start(job, locks):
        os.utime(other, (0, 0))
        time.sleep(0.5)
        assert time.time() - other.stat().st_mtime < 60  # refreshed while the job runs
        Path(job["runs"][0]).mkdir()
        (Path(job["runs"][0]) / "DONE").touch()
        return 0

    manifest.work([job], [0], start)
    assert manifest.complete(job) and not other.exists()


def test_input_check_runs_are_part_of_the_full_studies():
    check = {p for job in manifest.study_jobs(PLAN, "input_check", {"D2W512": 1}) for p in manifest.run_dirs(job)}
    full = {
        p
        for study in ("exp1_obs", "oracle_obs")
        for job in manifest.study_jobs(PLAN, study, {c: 1 for c in PLAN["seeds_per_process"]})
        if job["critic"] == "D2W512"
        for p in manifest.run_dirs(job)
    }
    assert len(check) == 12 and check <= full


def test_exp1_symmetric_is_only_the_symmetric_part_of_exp1():
    dirs = lambda study, keep: {
        p for job in manifest.study_jobs(PLAN, study, {"D4W1536": 1}) if keep(job) for p in manifest.run_dirs(job)
    }
    wanted = lambda job: job["critic"] == "D4W1536" and "info=symmetric" in job["overrides"]
    assert dirs("exp1_symmetric", lambda job: True) == dirs("exp1_obs", wanted)
