"""External instrument for clean, separate baseline and candidate checkouts."""
import argparse
import json
import re
import statistics
import os
from pathlib import Path
import subprocess as sp
import sys
import time

CASES = ("L", "S", "LL", "SS", "LS", "LLL", "SSS", "LLS", "LSS")
SECONDS = 2100


def worker():
    sys.path.insert(0, str(Path.cwd()))
    from experiments.exp12 import official_exp2 as exp
    import jax
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("Expected one visible GPU")
    log = Path(os.environ["EVENTS"])
    log.with_suffix(".pid").write_text(str(os.getpid()))
    after = exp.OfficialExp2._after_update
    checkpoint = exp.OfficialExp2._checkpoint

    def event(kind, count):
        with log.open("a") as stream:
            print(json.dumps([time.monotonic(), kind, count]), file=stream)

    def progress(self, trainer, batches, indices, snapshots):
        result = after(self, trainer, batches, indices, snapshots)
        n = trainer.update_step + len(indices)
        if n % 20 == 0:
            event("update", n)
        return result

    def timed(self, trainer):
        event("start", trainer.update_step)
        result = checkpoint(self, trainer)
        event("end", trainer.update_step)
        return result

    exp.OfficialExp2._after_update = progress
    exp.OfficialExp2._checkpoint = timed
    exp.main()


def summarize(events, start):
    count, since, durations = 0, None, []
    for at, kind, n in events:
        if at > start + SECONDS:
            break
        count = n
        if kind == "start":
            since = at
        if kind == "end":
            durations.append(at - since)
            since = None
    return dict(updates=count, updates_s=count / SECONDS, checkpoints_s=durations,
                incomplete_checkpoint_s=None if since is None else start + SECONDS - since)


def git(root, *args):
    return sp.check_output(["git", "-C", root, *args], text=True).strip()


def run(root, out, case, env_name, gpu):
    out.mkdir()
    children = []
    workers = []
    try:
        for name, args in (
            ("memory.csv", ["nvidia-smi", "-i", gpu, "--query-gpu=timestamp,uuid,memory.used,utilization.gpu,utilization.memory",
                            "--format=csv", "-l", "2"]),
            ("process.csv", ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid,used_gpu_memory",
                             "--format=csv,noheader,nounits", "-l", "2"]),
            ("sm_dram.txt", ["dcgmi", "dmon", "-i", gpu, "-e", "1002,1005", "-d", "2000"])):
            with (out / name).open("w") as file:
                children.append(sp.Popen(args, stdout=file, stderr=sp.STDOUT))
        start = time.monotonic()
        for i, size in enumerate(case):
            ident = dict(environment=env_name, seed=i + 1,
                         reference_regime="reference_large" if size == "L" else "reference_small")
            events = out / f"{i}.jsonl"
            with (out / f"{i}.log").open("w") as file:
                proc = sp.Popen([sys.executable, str(Path(__file__).resolve()), "--output",
                                 str(out / f"worker{i}"), "--identity", json.dumps(ident)],
                                cwd=root / "main", stdout=file, stderr=sp.STDOUT,
                                env=dict(os.environ, EVENTS=str(events), WANDB_DIR=str(out),
                                         WANDB_MODE="offline", JAX_PLATFORMS="cuda,cpu", MUJOCO_GL="egl",
                                         PYOPENGL_PLATFORM="egl", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                                         OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
            children.append(proc)
            workers.append((ident, events))
        while time.monotonic() < start + SECONDS:
            if any(p.poll() is not None for p in children):
                raise RuntimeError(f"Early exit; inspect {out}")
            time.sleep(1)
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=15)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()
    rows = []
    for ident, path in workers:
        lines = path.read_bytes().splitlines(keepends=True)
        rows.append(dict(identity=ident, **summarize(
            (json.loads(line) for line in lines if line.endswith(b"\n")), start)))
    samples = []
    for line in (out / "sm_dram.txt").read_text().splitlines():
        if line.split()[:2] == ["GPU", gpu]:
            try:
                samples.append(tuple(map(float, line.split()[-2:])))
            except ValueError:
                continue
    for i, row in enumerate(rows):
        pid = (out / f"{i}.pid").read_text()
        usage = [v.strip() for line in (out / "process.csv").read_text().splitlines()
                 if "," in line for k, v in [line.split(",", 1)] if k.strip() == pid]
        row["peak_MiB"] = max((int(v) for v in usage if v.isdigit()), default=None)
    memory = [line.split(",")[2].strip().split()[0] for line in
              (out / "memory.csv").read_text().splitlines() if line.count(",") == 4]
    telemetry = dict(peak_MiB=max((int(v) for v in memory if v.isdigit()), default=None),
                     mean_sm_active=statistics.mean(a for a, b in samples) if samples else None,
                     mean_dram_active=statistics.mean(b for a, b in samples) if samples else None)
    result = dict(telemetry=telemetry, commit=git(root, "rev-parse", "HEAD"), case=case, seconds=SECONDS,
                  workers=rows, aggregate_updates_s=sum(r["updates_s"] for r in rows),
                  gpu_index=gpu, mps_pipe_configured=bool(os.getenv("CUDA_MPS_PIPE_DIRECTORY")))
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    if not samples or not telemetry["peak_MiB"] or not all(r["updates"] for r in rows):
        raise RuntimeError("Missing telemetry or updates; inspect raw files")


def compare_records(left, right):
    """Compare complete common rows. A timed cutoff can leave a partial tail."""
    source = re.compile(rb'("source_sha256": ")[0-9a-f]{64}"')
    count = 0
    with left.open("rb") as a, right.open("rb") as b:
        for x, y in zip(a, b):
            if not x.endswith(b"\n") or not y.endswith(b"\n"):
                break
            if source.sub(b"", x) != source.sub(b"", y):
                raise ValueError(f"Scientific record mismatch at row {count} in {right}")
            if json.loads(x)["reference_update_step"] != count:
                raise ValueError(f"Gap or duplicate at row {count} in {left}")
            count += 1
    if count == 0:
        raise ValueError("No comparable records")
    return count


def main():
    parser = argparse.ArgumentParser()
    for name in ("baseline", "candidate", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("gpu", type=int)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--environment", default="hopper-hop")
    args = parser.parse_args()
    roots = [args.baseline.resolve(), args.candidate.resolve()]
    base = git(roots[0], "rev-parse", "HEAD")
    if base != "bf54da401e37f896352d41ef5a8dc57aeb528d13" or git(roots[1], "branch", "--show-current") != "exp2-speed-v2":
        parser.error("Wrong baseline or candidate branch")
    if git(roots[1], "rev-parse", "HEAD") == base:
        parser.error("Candidate has no changes")
    git(roots[1], "merge-base", "--is-ancestor", base, "HEAD")
    if any(git(r, "status", "--porcelain") for r in roots):
        parser.error("Clean checkouts required")
    if not os.getenv("SLURM_JOB_ID") or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 1:
        parser.error("Require a one-GPU Slurm allocation")
    out = args.out.resolve()
    out.mkdir(parents=True)
    for j, case in enumerate([args.case] if args.case else CASES):
        for i in (j % 2, 1 - j % 2):
            run(roots[i], out / (case + ("-candidate" if i else "-baseline")),
                case, args.environment, str(args.gpu))
        common = [compare_records(*(out / f"{case}-{rev}" / f"worker{i}" / "shadow_updates.jsonl"
                                    for rev in ("baseline", "candidate"))) for i in range(len(case))]
        (out / f"{case}-matching-prefix.json").write_text(json.dumps(common))


if __name__ == "__main__":
    if "EVENTS" in os.environ and "--identity" in sys.argv:
        worker()
    else:
        main()
