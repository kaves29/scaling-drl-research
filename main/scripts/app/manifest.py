"""Lists, runs and checks the jobs of a study (configs/app/studies.yaml).

    python scripts/app/manifest.py build  --study exp1 --out /abs/jobs/exp1.jsonl [--seeds-per-process D2W512=5 ...]
    python scripts/app/manifest.py run    --jobs /abs/jobs/exp1.jsonl /abs/jobs/oracle.jsonl [--critic-workers D2W512=7 D4W1024=5 D4W1536=3]
    python scripts/app/manifest.py status --jobs /abs/jobs/exp1.jsonl

One line = one process = one condition with a few seeds. `run` starts --workers processes that share the GPU and take
the next free job of the whole list until none is left. Any number of pods may work on the same files at the same time:
every run is claimed with a file lock in <results>/<project>/_claims (also its log and its failures). Finished jobs are
skipped, interrupted ones resume. A job that runs out of memory stops its worker (never the last one), so a GPU that is
too small for --workers processes ends up with as many as fit. A pod that loses its GPU stops at the first run that
reports it, instead of failing every run of the queue. The filesystem must support flock between nodes (CephFS does); where it does not, give
every pod its own part of the list with --shard i/n.
Some nodes do not honour flock between each other, so a claim also creates <run>.alive (an exclusive create), which the
worker refreshes while the job runs. Another pod takes it over only after STALE seconds without a refresh.
The queue follows the claim queue of the core study (branch exp2-official, experiments/exp12/official_exp2_queue.py).
"""

import argparse
import fcntl
import itertools
import json
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omegaconf import OmegaConf  # noqa: E402

from application import config  # noqa: E402

MAIN = Path(__file__).resolve().parents[2]
MAX_FAILURES = 3  # of one job in one `run` call
BEAT, STALE = 30, 300  # seconds: how often a running job's markers are refreshed, and when another pod may take over


def study_jobs(plan, name, seeds_per_process, extra=()):
    """The jobs of one study; every run appears in exactly one of them."""
    study = plan["studies"][name]
    grid = study.get("grid", {})
    fixed = [f"{k}={json.dumps(v)}" for k, v in study.get("fixed", {}).items()]
    jobs = []
    for environment, critic, values in itertools.product(
        study.get("environments", plan["environments"]), study.get("critics", [None]), itertools.product(*grid.values())
    ):
        overrides = [f"app/env@env={environment}", *(f"{k}={v}" for k, v in zip(grid, values)), *fixed, *extra]
        if critic:
            blocks, width = critic[1:].split("W")
            overrides += [f"critic_num_blocks={blocks}", f"critic_hidden_dim={width}"]
        tuned = [f"{k.split('.')[-1]}{v}" for k, v in zip(grid, values) if k.startswith("task.")]
        if study["config"] == "app/base":  # development runs: the study and tuned values go into the run name
            overrides.append(f"exp_name={'_'.join([name, *tuned])}")
        k = int(seeds_per_process.get(critic, len(study["seeds"])))
        for i in range(0, len(study["seeds"]), k):
            seeds = study["seeds"][i : i + k]
            jobs.append(
                {
                    "study": name,
                    "critic": critic,
                    "experiment": study.get("experiment", "app_train"),
                    "config": study["config"],
                    "seeds": seeds,
                    "overrides": [*overrides, f"seeds=[{','.join(map(str, seeds))}]"],
                }
            )
    # Low seeds first: the pilots need seeds 1-3 of Experiment 1.
    return sorted(jobs, key=lambda job: job["seeds"][0])


def run_dirs(job):
    """Where this job's runs end up."""
    from application.logging import run_dir

    cfg = config.compose(job["config"], job["overrides"])
    if job["experiment"] == "app_ledger":
        return [
            config.results_dir(cfg) / cfg.project_name / f"{cfg.env_name}_{critic}_seed{seed}.json"
            for critic in cfg.ledger.critics
            for seed in cfg.seeds
        ]
    return [run_dir(cfg, seed) for seed in cfg.seeds]


def finished(path):
    return path.exists() if path.suffix == ".json" else (path / "DONE").exists()


def build(args):
    plan = OmegaConf.to_container(OmegaConf.load(config.CONFIG_DIR / "app" / "studies.yaml"))
    grouping = {**plan["seeds_per_process"], **{k: int(v) for k, v in (x.split("=") for x in args.seeds_per_process)}}
    jobs = study_jobs(plan, args.study, grouping, args.overrides)
    for job in jobs:
        job["runs"] = [str(p) for p in run_dirs(job)]
    runs = [p for job in jobs for p in job["runs"]]
    expected = plan["studies"][args.study]["runs"]
    found = len(jobs) if args.study == "pilot1" else len(runs)
    if len(set(runs)) != len(runs) or found != expected:
        raise SystemExit(f"{args.study}: {found} runs ({len(set(runs))} different), but the study needs {expected}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(job) + "\n" for job in jobs))
    print(f"[manifest] {args.study}: {expected} runs in {len(jobs)} jobs -> {out}")


def marker(run):
    return run.parent / "_claims" / f"{run.name}.alive"


def mark(path):
    """True if this pod now owns the marker: it was free, this pod's own, or not refreshed for STALE seconds."""
    me = socket.gethostname()
    try:
        with path.open("x") as f:
            f.write(me)
        return True
    except FileExistsError:
        pass
    try:
        if time.time() - path.stat().st_mtime < STALE and path.read_text() != me:
            return False
        old = path.with_name(f"{path.name}.{me}.old")
        path.rename(old)  # only one of two pods that take over succeeds
        old.unlink()
    except FileNotFoundError:
        return False
    return mark(path)


def unmark(runs):
    for run in runs:
        path = marker(Path(run))
        if path.exists() and path.read_text() == socket.gethostname():
            path.unlink(missing_ok=True)


def beat(job, stop):
    while not stop.wait(BEAT):
        for run in job["runs"]:
            try:
                os.utime(marker(Path(run)))
            except OSError:  # a passing file system error must not end the refreshing
                pass


def claim(job):
    """Exclusive locks on all runs of a job, or None if another worker holds one. A lock ends with the processes that
    hold it (also when they are killed), so an interrupted run is free again and resumes from its last save."""
    locks = []
    for path in sorted(Path(p) for p in job["runs"]):
        folder = path.parent / "_claims"
        folder.mkdir(parents=True, exist_ok=True)
        locks.append((folder / f"{path.name}.lock").open("a"))
        try:
            fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            release(locks)
            unmark(sorted(job["runs"])[: len(locks) - 1])
            return None
        if not mark(marker(path)):
            release(locks)
            unmark(sorted(job["runs"])[: len(locks) - 1])
            return None
    return locks


def release(locks):
    for lock in locks:
        lock.close()


def complete(job):
    return all(finished(Path(p)) for p in job["runs"])


def launch(job, locks):
    """Runs one job in its own process, which shares the locks: they outlive this worker if only the worker dies."""
    first = Path(job["runs"][0])
    command = [
        sys.executable,
        "run.py",
        "--experiment",
        job["experiment"],
        "--config_name",
        job["config"],
        *itertools.chain(*(("--overrides", x) for x in job["overrides"])),
    ]
    with (first.parent / "_claims" / f"{first.name}.log").open("ab") as log:
        return subprocess.run(
            command, cwd=MAIN, stdout=log, stderr=subprocess.STDOUT, pass_fds=[x.fileno() for x in locks]
        ).returncode


def new_log(log, since):
    """What the job's log holds after byte `since`, lower case."""
    if not log.exists():
        return b""
    with log.open("rb") as f:
        f.seek(since)
        return f.read().lower()


def out_of_memory(text):
    """Whether JAX or Warp reports that it ran out of memory."""
    return b"resource_exhausted" in text or b"out of memory" in text


def retire(alive):
    """True if this worker may stop: another one stays to run the jobs."""
    workers, lock = alive
    with lock:
        if workers[0] <= 1:
            return False
        workers[0] -= 1
        return True


def work(jobs, failures, start=launch, alive=None):
    """One worker: claims and runs unfinished jobs until none is free. Jobs that failed here go to the back of the
    queue, and after MAX_FAILURES they are left to the next pod."""
    while True:
        for i in sorted(range(len(jobs)), key=lambda i: failures[i]):  # stable: otherwise the order of the files
            if failures[i] >= MAX_FAILURES or complete(jobs[i]):
                continue
            locks = claim(jobs[i])
            if locks is not None:
                break
        else:
            if alive is not None:  # only workers that still run count in retire()
                with alive[1]:
                    alive[0][0] -= 1
            return
        try:
            if complete(jobs[i]):  # finished by another worker between the check and the claim
                continue
            first = Path(jobs[i]["runs"][0])
            print(f"[manifest] start {first.name} (seeds {jobs[i]['seeds']})", flush=True)
            log = first.parent / "_claims" / f"{first.name}.log"
            since = log.stat().st_size if log.exists() else 0
            stop = threading.Event()
            threading.Thread(target=beat, args=(jobs[i], stop), daemon=True).start()
            try:
                code = start(jobs[i], locks)
            finally:
                stop.set()
            if code == 0 and complete(jobs[i]):
                print(f"[manifest] done {first.name}", flush=True)
                continue
            text = new_log(log, since)
            if code and b"no visible gpu device" in text:  # the pod's fault: no failure is counted against the run
                raise SystemExit(f"[manifest] this pod sees no GPU any more (run {first.name}); stopping")
            # shortcut: several processes failing at once stop several workers; the next pod starts with all of them.
            shrink = alive is not None and out_of_memory(text) and retire(alive)
            failures[i] += not shrink  # a run that did not fit is not a broken run
            row = {"time": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(), "exit": code}
            with (first.parent / "_claims" / f"{first.name}.failures.jsonl").open("a") as record:
                record.write(json.dumps(row) + "\n")
            print(f"[manifest] FAILED {first.name}: exit {code}, {failures[i]} of {MAX_FAILURES}", flush=True)
            if shrink:
                print(f"[manifest] out of memory: {alive[0][0]} workers left", flush=True)
                return
        finally:
            unmark(jobs[i]["runs"])
            release(locks)


def read_jobs(paths):
    return [json.loads(x) for path in paths for x in Path(path).read_text().splitlines()]


def run(args):
    index, count = (int(x) for x in args.shard.split("/"))
    if not 0 <= index < count or args.workers < 1:
        raise SystemExit("use --shard 0/n ... n-1/n and at least 1 worker")
    jobs = read_jobs(args.jobs)[index::count]
    per_critic = {k: int(v) for k, v in (x.split("=") for x in args.critic_workers)}
    lost = 0
    # One critic size at a time, so that the number of processes on the GPU fits that size. Smallest first.
    for critic in [*per_critic, None]:
        group = [j for j in jobs if (j.get("critic") if j.get("critic") in per_critic else None) == critic]
        workers = per_critic.get(critic, args.workers)
        failures = [0] * len(group)
        alive = ([workers], threading.Lock())
        with ThreadPoolExecutor(workers) as pool:
            for worker in [pool.submit(work, group, failures, alive=alive) for _ in range(workers)]:
                worker.result()
        lost += sum(n >= MAX_FAILURES for n in failures)
    print("[manifest] no free jobs left", flush=True)
    raise SystemExit(f"[manifest] {lost} jobs failed {MAX_FAILURES} times here; see _claims/" if lost else 0)


def status(args):
    jobs = read_jobs(args.jobs)
    missing = [p for job in jobs for p in job["runs"] if not finished(Path(p))]
    print(f"[manifest] {sum(len(j['runs']) for j in jobs) - len(missing)} finished, {len(missing)} missing")
    for path in missing if args.verbose else []:
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build")
    b.add_argument("--study", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seeds-per-process", nargs="*", default=[], metavar="CRITIC=K")
    b.add_argument("--overrides", action="append", default=[], help="added to every job, e.g. results_root=/abs/path")
    r = commands.add_parser("run")
    r.add_argument("--jobs", required=True, nargs="+")
    r.add_argument("--workers", type=int, default=1, help="jobs at the same time on this GPU")
    r.add_argument("--critic-workers", nargs="*", default=[], metavar="CRITIC=W", help="replaces --workers per critic")
    r.add_argument("--shard", default="0/1", metavar="INDEX/COUNT")
    s = commands.add_parser("status")
    s.add_argument("--jobs", required=True, nargs="+")
    s.add_argument("--verbose", action="store_true", help="list the missing runs")
    args = parser.parse_args()
    {"build": build, "run": run, "status": status}[args.command](args)
