"""Lists, runs and checks the jobs of a study (configs/app/studies.yaml).

    python scripts/app/manifest.py build  --study exp1 --out /abs/jobs/exp1.jsonl [--seeds-per-process D2W512=5 ...]
    python scripts/app/manifest.py run    --jobs /abs/jobs/exp1.jsonl --shard 0/45
    python scripts/app/manifest.py status --jobs /abs/jobs/exp1.jsonl

One line = one process = one condition with a few seeds. `run` works through every n-th job; a finished job is
skipped and an interrupted one resumes, so after a failure start the same shard again. Shards of one file never
overlap. Do not build a study with another grouping while its jobs run: two processes could train the same seed.
"""

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from omegaconf import OmegaConf  # noqa: E402

from application import config  # noqa: E402

MAIN = Path(__file__).resolve().parents[2]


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


def run(args):
    index, count = (int(x) for x in args.shard.split("/"))
    if not 0 <= index < count:
        raise SystemExit(f"--shard {args.shard}: use 0/n ... n-1/n")
    jobs, failed = [json.loads(x) for x in Path(args.jobs).read_text().splitlines()][index::count], 0
    for i, job in enumerate(jobs):
        if all(finished(Path(p)) for p in job["runs"]):
            print(f"[manifest] job {i + 1}/{len(jobs)} is complete; skipped", flush=True)
            continue
        command = [
            sys.executable,
            "run.py",
            "--experiment",
            job["experiment"],
            "--config_name",
            job["config"],
            *itertools.chain(*(("--overrides", x) for x in job["overrides"])),
        ]
        print(f"[manifest] job {i + 1}/{len(jobs)}: {' '.join(job['overrides'])}", flush=True)
        # One failing condition must not stop the others; the exit status still reports it.
        failed += subprocess.run(command, cwd=MAIN).returncode != 0
    raise SystemExit(
        f"[manifest] {failed} of {len(jobs)} jobs failed; start this shard again to retry" if failed else 0
    )


def status(args):
    jobs = [json.loads(x) for x in Path(args.jobs).read_text().splitlines()]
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
    r.add_argument("--jobs", required=True)
    r.add_argument("--shard", default="0/1", metavar="INDEX/COUNT")
    s = commands.add_parser("status")
    s.add_argument("--jobs", required=True)
    s.add_argument("--verbose", action="store_true", help="list the missing runs")
    args = parser.parse_args()
    {"build": build, "run": run, "status": status}[args.command](args)
