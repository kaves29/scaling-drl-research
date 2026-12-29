"""The task list of the Exp3 online pilot, run by index on Slurm arrays and k8s indexed Jobs.

    exam-exp1   exam of the finished Experiment 1 runs under --runs (no training)
    train       new runs with snapshots (resumes; exit 75 means "start me again")
    exam-new    exam of every snapshot of the runs that `train` wrote
    files       list what exam-exp1 reads, to copy runs to another cluster

Task i is the same in every job. With --pack N, index i runs tasks i*N to i*N+N-1 together
on one GPU. Finished work is skipped, so resubmitting is always safe.
"""

import argparse
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from experiments.exp12.exp3_online_train import CRITICS, EXIT_RESUME
from experiments.exp12.state import latest_state_dir

MAIN = Path(__file__).resolve().parents[2]
# Owner's choice, 2026-12-29: three tasks with a size gap, humanoid-run as the control.
ENVIRONMENTS = ("dog-run", "dog-trot", "myo-pen-twirl", "humanoid-run")
SEEDS = (1, 2, 3)
CELLS = tuple(itertools.product(ENVIRONMENTS, CRITICS, SEEDS))
# The second name is the earlier official campaign (f597ee9), reused by Experiment 1.
EXP1_PROJECTS = ("echocritic_official_exp1", "echocritic_method_c_ten_96")


def name(cell):
    environment, critic, seed = cell
    return f"{environment}_{critic}_seed{seed}"


def find_runs(roots):
    """Finished runs of the wanted cells anywhere under the given folders."""
    found = {}
    for root in roots:
        for path in sorted(Path(root).rglob("run_metadata.json")):
            run_dir = path.parent
            if not (run_dir / "DONE").exists():
                continue
            metadata = json.loads(path.read_text())
            cfg = metadata["resolved_config"]
            # Exp2, pilot and development runs can lie under the same root.
            if (
                metadata["identity"]["experiment"] != "exp1"
                or cfg.get("run_role") != "confirmatory"
                or cfg.get("project_name") not in EXP1_PROJECTS
            ):
                continue
            size = cfg["critic_num_blocks"], cfg["critic_hidden_dim"]
            critic = next((c for c, s in CRITICS.items() if s == size), None)
            cell = cfg["env_name"], critic, int(cfg["seed"])
            if cell not in CELLS:
                continue
            if found.setdefault(cell, run_dir) != run_dir:
                raise SystemExit(
                    f"two finished runs of {name(cell)}: {found[cell]} and {run_dir}; "
                    "narrow --runs"
                )
    return found


def required_files(run_dir):
    state = latest_state_dir(Path(run_dir) / "state")
    files = [Path(run_dir) / n for n in ("DONE", "run_metadata.json", "state/LATEST")]
    # The exam never reads the replay buffer, which is most of a state.
    files += [
        p
        for p in sorted(state.rglob("*"))
        if p.is_file() and not p.name.startswith("buffer")
    ]
    return files


def train_command(cell, results):
    environment, critic, seed = cell
    command = [sys.executable, "-B", "-m", "experiments.exp12.exp3_online_train"]
    command += ["--env", environment, "--critic", critic, "--seed", str(seed)]
    return command + ["--run-dir", str(results / "runs" / name(cell))]


def exam_command(run_dir, output, workers, state=None):
    command = [sys.executable, "-B", "-m", "experiments.exp12.exp3_exam"]
    command += ["--run-dir", str(run_dir), "--output", str(output)]
    command += ["--workers", str(workers)]
    return command + (["--state", str(state)] if state else [])


def commands(mode, cell, results, runs, workers):
    """The programs one task still has to run, in order."""
    if mode == "train":
        if (results / "runs" / name(cell) / "DONE").exists():
            return []
        return [train_command(cell, results)]
    if mode == "exam-exp1":
        if cell not in runs:
            raise SystemExit(f"no finished run of {name(cell)} under --runs")
        output = results / "exams" / "exp1" / f"{name(cell)}.json"
        if output.exists():
            return []
        return [exam_command(runs[cell], output, workers)]
    run_dir = results / "runs" / name(cell)
    snapshots = sorted((run_dir / "snapshots").glob("step_*[0-9]"))
    if not (run_dir / "DONE").exists() or not snapshots:
        raise SystemExit(f"{name(cell)}: training is not finished")
    found = []
    for snapshot in snapshots:
        output = results / "exams" / "new" / f"{name(cell)}_{snapshot.name}.json"
        if not output.exists():
            found.append(exam_command(run_dir, output, workers, snapshot))
    return found


def run_together(queues, results, mode, log_names, asked):
    """Each queue runs its commands one by one; queues run side by side."""
    running, codes = {}, []
    results.joinpath("logs").mkdir(parents=True, exist_ok=True)

    def start(i):
        with (results / "logs" / f"{mode}_{log_names[i]}.log").open("ab") as log:
            running[i] = subprocess.Popen(
                queues[i].pop(0), cwd=MAIN, stdout=log, stderr=subprocess.STDOUT
            )
        print(f"[exp3] start {mode} {log_names[i]}", flush=True)

    def stop(*_):
        asked.append(True)
        for process in running.values():
            process.send_signal(signal.SIGTERM)  # training saves its state first

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        for i, queue in enumerate(queues):
            if queue and not asked:
                start(i)
        while running:
            time.sleep(0.2)
            for i, process in list(running.items()):
                if (code := process.poll()) is None:
                    continue
                del running[i]
                codes.append(code)
                print(f"[exp3] end {mode} {log_names[i]}: exit {code}", flush=True)
                if code == 0 and queues[i] and not asked:
                    start(i)
    finally:
        signal.signal(signal.SIGTERM, previous)
        for process in running.values():
            process.kill()
    if any(c not in (0, EXIT_RESUME, -signal.SIGTERM) for c in codes):
        return 1
    return EXIT_RESUME if asked or any(codes) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("train", "exam-exp1", "exam-new", "files"))
    parser.add_argument("--results", type=Path, help="absolute results folder")
    parser.add_argument("--runs", type=Path, nargs="+", default=[], help="Exp1 roots")
    parser.add_argument("--index", type=int, help="default: every task, one by one")
    parser.add_argument("--pack", type=int, default=1, help="tasks sharing one GPU")
    parser.add_argument("--cores", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args()
    runs = find_runs(args.runs)
    if args.mode == "files":
        for cell in CELLS:
            if cell not in runs:
                print(f"missing: {name(cell)}", file=sys.stderr)
                continue
            print(*required_files(runs[cell]), sep="\n")
        return int(len(runs) != len(CELLS))
    if args.results is None or not args.results.is_absolute():
        parser.error("--results must be an absolute path")
    if args.index is None:
        indices = range(len(CELLS))
    else:
        first = args.index * args.pack
        indices = range(first, min(first + args.pack, len(CELLS)))
    workers = max(1, args.cores // args.pack)
    if args.pack > 1:
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{0.9 / args.pack:.3f}"
    codes, asked = [], []
    for first in range(0, len(indices), args.pack):
        chunk = [CELLS[i] for i in indices[first : first + args.pack]]
        queues = [commands(args.mode, c, args.results, runs, workers) for c in chunk]
        names = [name(c) for c in chunk]
        codes.append(run_together(queues, args.results, args.mode, names, asked))
        if codes[-1] == EXIT_RESUME:
            break
    return 1 if 1 in codes else max(codes, default=0)


if __name__ == "__main__":
    sys.exit(main())
