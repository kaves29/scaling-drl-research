"""One shared pool of Exp3 Pilot 3 tasks for any number of one-GPU jobs.

A task is one test (screen, a, b) of one parent. Every job runs this program on the same
results directory: it claims free tasks, keeps its GPU and cores filled, and exits as soon
as it has nothing running and nothing to claim. It loads neither JAX nor a parent itself.

A claim is an exclusively created file claims/<parent>.<test>/<attempt>, refreshed while the
task runs (the claim idea of the application study's queue; file locks are not trusted
between nodes). An attempt not refreshed for STALE seconds is taken over by creating the
next attempt, which only one job can do.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

MAIN = Path(__file__).resolve().parents[1]
ENVIRONMENTS = {1: ("dog-run", "humanoid-run"), 2: ("myo-key-turn", "myo-pen-twirl")}
TESTS = ("screen", "a", "b")
POLL, BEAT, STALE = 2, 30, 300  # seconds
MAX_FAILURES = 3  # attempts of one task over all jobs, and failures seen by one job


def stage_parents(stage):
    """Environments alternate, so memory-heavy and light simulators share a job."""
    return [
        f"{environment}_seed{seed}_reference_{size}"
        for seed in (3, 4, 5)
        for size in ("small", "large")
        for environment in ENVIRONMENTS[stage]
    ]


class Pool:
    MODULE = "experiments.exp12.exp3_pilot3_tests"  # the program one task runs

    def __init__(self, args):
        self.args = args
        self.parents = args.parents or stage_parents(args.stage)
        self.output, self.logs = args.results / "parents", args.results / "logs"
        self.source = {
            "pilot_commit": args.source_commit,
            "exp2_commit": args.exp2_commit,
        }
        self.owner = f"{os.environ.get('SLURM_JOB_ID', 'local')}-{socket.gethostname()}-{os.getpid()}"
        self.done, self.decisions = {}, {}
        self.running, self.failed_here = {}, set()

    def log(self, event, task=None, **details):
        """Every event goes to the job's output and to its own record file."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        row = {"time": now, "job": self.owner, "event": event}
        row |= {"task": " ".join(task)} if task else {}
        with (self.logs / f"pool_{self.owner}.jsonl").open("a") as file:
            file.write(json.dumps(row | details) + "\n")
        text = " ".join(f"{k}={v}" for k, v in details.items())
        print(f"[pool] {now} {event} {row.get('task', '')} {text}", flush=True)

    def result(self, parent, test):
        """The finished result, or None. Results of another commit stop the job."""
        if (parent, test) not in self.done:
            path = self.output / parent / f"{test}.json"
            if not path.is_file():
                return None
            record = json.loads(path.read_text())
            if record["source"] != self.source:
                raise SystemExit(f"{path} was written by another commit")
            # Only the screen's verdict is needed again.
            self.done[parent, test] = {"usable": record["result"].get("usable")}
        return self.done[parent, test]

    def all_done(self, test):
        return all(self.result(parent, test) for parent in self.parents)

    def gate(self, stage):
        """The decision printed by the pilot's own gate command."""
        command = [sys.executable, "-B", "-m", "experiments.exp12.exp3_pilot3_gates"]
        command += ["--results", str(self.output), "--stage", stage]
        text = subprocess.run(
            command,
            cwd=MAIN,
            env={**os.environ, "JAX_PLATFORMS": "cpu"},
            stdout=subprocess.PIPE,
            text=True,
            check=True,
        ).stdout
        report = json.loads(text[text.index("{\n") :])
        self.log("gate", stage=stage, decision=report["decision"])
        return report["decision"]

    def stage_one(self):
        if "stage 1" not in self.decisions:
            self.decisions["stage 1"] = self.gate("1")
        return self.decisions["stage 1"]

    def exp2_finished(self, parent):
        return (self.args.exp2_results / parent / "analysis.json").is_file()

    def screened_together(self, parent):
        """Parents whose screens must all pass before Test A of this parent.

        Replacement is decided before any Test A result. After a clear pass the owner's
        rule runs stage 2 as parents become ready, so there it is decided per seed.
        """
        if self.args.stage == 2 and self.stage_one() == "CLEAR PASS":
            seed = parent.rsplit("_", 1)[0]
            return [p for p in self.parents if p.rsplit("_", 1)[0] == seed]
        return self.parents

    def released(self, parent, test):
        if test == "screen":
            waits = self.args.stage == 2 and self.stage_one() != "CLEAR PASS"
            return all(map(self.exp2_finished, self.parents if waits else [parent]))
        if test == "a":
            screens = [self.result(p, "screen") for p in self.screened_together(parent)]
            return all(screen and screen["usable"] for screen in screens)
        if not self.result(parent, "a"):
            return False
        if self.args.stage == 2:  # the stage rule has no stop between A and B here
            return True
        if self.all_done("a"):
            return self.stage_one() == "PENDING"
        return self.args.release_b_early

    def attempts(self, task):
        """State of an unfinished task and the number of its next attempt."""
        folder = self.args.results / "claims" / ".".join(task)
        names = os.listdir(folder) if folder.is_dir() else []
        last = max((int(n) for n in names if n.isdigit()), default=0)
        if last and not {f"{last}.failed", f"{last}.stopped"} & set(names):
            if time.time() - (folder / str(last)).stat().st_mtime < STALE:
                return "running", last
        # An attempt that ended without a word may have taken its job down: a failure.
        failures = last - sum(name.endswith(".stopped") for name in names)
        return ("given up" if failures >= MAX_FAILURES else "free"), last + 1

    def state(self, parent, test):
        if self.result(parent, test):
            return "finished"
        state = self.attempts((parent, test))[0]
        if state == "free" and not self.released(parent, test):
            return "waiting"
        return state

    def claimable(self):
        """Free tasks that fit: fresh ones first, then the test this job runs least."""
        found = []
        for test in filter(self.fits, self.args.tests):
            busy = sum(task[1] == test for task in self.running)
            for parent in self.parents:
                task = parent, test
                if task in self.failed_here or self.result(*task):
                    continue
                state, attempt = self.attempts(task)
                if state == "free" and self.released(*task):
                    found.append((attempt, busy, task))
        return [(task, n) for n, _, task in sorted(found, key=lambda x: x[:2])]

    def fits(self, test):
        used = sum(1 / self.args.slots[task[1]][0] for task in self.running)
        return used + 1 / self.args.slots[test][0] <= 1 + 1e-9

    def start(self, task, attempt):
        claim = self.args.results / "claims" / ".".join(task) / str(attempt)
        claim.parent.mkdir(parents=True, exist_ok=True)
        try:
            with claim.open("x") as file:
                file.write(self.owner)
        except FileExistsError:
            return
        if self.result(*task):  # finished between the check and the claim
            return
        parent, test = task
        slots, workers = self.args.slots[test]
        command = [sys.executable, "-B", "-m", self.MODULE]
        command += ["--stage", test, "--run-dir", str(self.args.exp2_results / parent)]
        command += ["--exp2-commit", self.args.exp2_commit]
        command += ["--results", str(self.output), "--workers", str(workers)]
        with (self.logs / f"{parent}_{test}.{attempt}.log").open("ab") as log:
            process = subprocess.Popen(
                command,
                cwd=MAIN,
                env={
                    **os.environ,
                    "XLA_PYTHON_CLIENT_MEM_FRACTION": f"{0.9 / slots:.3f}",
                },
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self.running[task] = process, claim, time.monotonic()
        self.log("start", task, attempt=attempt, workers=workers)

    def stop(self, task):
        process, claim, began = self.running.pop(task)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        return claim, round(time.monotonic() - began)

    def look_after(self, beat):
        """Collect ended tasks and refresh the claims of the others."""
        for task, (process, claim, _) in list(self.running.items()):
            if process.poll() is not None:
                claim, seconds = self.stop(task)
                if self.result(*task):
                    self.log("done", task, seconds=seconds)
                    continue
                claim.with_name(f"{claim.name}.failed").touch()
                self.failed_here.add(task)
                code = process.returncode
                self.log("FAILED", task, seconds=seconds, exit=code)
            elif claim.with_name(str(int(claim.name) + 1)).exists():
                self.stop(task)
                self.log("lost", task, reason="another job took it over")
            elif beat:
                os.utime(claim)

    def run(self):
        self.pin()
        if self.args.stage == 2 and self.stage_one() not in (
            "CLEAR PASS",
            "PARTLY THERE",
        ):
            raise SystemExit("stage 1 does not call for stage 2")
        beaten = time.monotonic()
        try:
            while True:
                beat = time.monotonic() - beaten >= BEAT
                beaten = time.monotonic() if beat else beaten
                self.look_after(beat)
                if len(self.failed_here) < MAX_FAILURES:
                    if tasks := self.claimable():
                        self.start(*tasks[0])
                    elif self.running:
                        time.sleep(POLL)
                    else:
                        self.log("nothing to claim")
                        break
                elif self.running:
                    time.sleep(POLL)
                else:
                    self.log("too many failures here, leaving the rest to other jobs")
                    break
        finally:
            for task in list(self.running):
                claim, seconds = self.stop(task)
                claim.with_name(f"{claim.name}.stopped").touch()
                self.log("stopped", task, seconds=seconds)
        return self.report()

    def pin(self):
        """All jobs of one results directory run the same two commits."""
        commits = f"pin_{self.args.source_commit}_{self.args.exp2_commit}"
        (self.args.results / commits).touch()
        if len(list(self.args.results.glob("pin_*"))) > 1:
            raise SystemExit(f"{self.args.results} is pinned to another commit")

    def report(self):
        """Unfinished tasks, the decision once all is done, and the exit code."""
        if all(self.all_done(test) for test in TESTS):
            self.gate("1" if self.args.stage == 1 else "final")
        trouble = False
        for parent in self.parents:
            if (self.result(parent, "screen") or {}).get("usable") is False:
                trouble = True
                print(
                    f"[pool] {parent}: no better than random, give --parents with the "
                    "next seed for both references"
                )
        for test in self.args.tests:
            for parent in self.parents:
                state = self.state(parent, test)
                trouble |= state == "given up" or (parent, test) in self.failed_here
                if state != "finished" or self.args.status:
                    print(f"[pool] {parent} {test}: {state}")
        return int(trouble)


def slot(text):
    test, _, numbers = text.partition("=")
    slots, _, workers = numbers.partition(":")
    if test not in TESTS or int(slots) < 1:
        raise argparse.ArgumentTypeError(
            f"use TEST=SLOTS or TEST=SLOTS:WORKERS: {text}"
        )
    return test, (int(slots), int(workers or 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exp2-results", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--exp2-commit", required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--parents", nargs="+", help="replaces the stage's 12 parents")
    parser.add_argument("--cores", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument(
        "--slots",
        type=slot,
        nargs="+",
        default=[],
        metavar="TEST=SLOTS[:WORKERS]",
        help="tasks of a kind that fill one job; workers default to cores / slots",
    )
    parser.add_argument(
        "--release-b-early",
        action="store_true",
        help="stage 1: do not wait for the other parents' Test A (off by default)",
    )
    parser.add_argument("--status", action="store_true", help="list tasks and exit")
    args = parser.parse_args()
    slots = dict.fromkeys(TESTS, (3, 0)) | dict(args.slots)
    args.slots = {t: (n, w or max(1, args.cores // n)) for t, (n, w) in slots.items()}
    pool = Pool(args)
    pool.logs.mkdir(parents=True, exist_ok=True)
    pool.output.mkdir(exist_ok=True)
    if args.status:
        return pool.report()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    return pool.run()


if __name__ == "__main__":
    sys.exit(main())
