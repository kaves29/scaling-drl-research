"""Shared lock-based pool over exactly 16 admitted original Exp1 parents."""
import argparse
import hashlib
import multiprocessing
from pathlib import Path
import signal
import time

from experiments.exp12.exp3_pilot2_unified_contract import (
    PROTOCOL, PARENTS, UNIFIED_PROTOCOLS, WORKERS_PER_GPU)
from experiments.exp12.replay_exp2_contract import admit_parent
from experiments.exp12.exp3_pilot2_restore import WRITER_COMMIT, verify_source_compatibility
from infra.nrp.exp3_pilot2_pool import bind_pool, clean_source_commit, work


def admit_population(manifest, digest):
    manifest = Path(manifest).resolve(strict=True)
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
        raise ValueError("original Exp1 manifest SHA mismatch")
    rows = {}
    for env, seed, regime in PARENTS:
        identity = dict(environment=env, seed=seed, reference_regime="reference_" + regime)
        _, parent = admit_parent(manifest, identity)
        rows[(env, seed, regime)] = dict(manifest=str(manifest), identity=identity, parent=parent)
    if len(rows) != 16:
        raise ValueError("unified pool requires all 16 parents")
    return rows


def worker(args, rows, binding, stop):
    from experiments.exp12.exp3_pilot2_unified import run_parent_row

    def run(row, output, stopping):
        return run_parent_row(row, output, binding, stopping, args.wandb_entity)

    work(args.pool, rows, binding, stop.is_set, run)


def supervise(args, rows, binding):
    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    interrupted = False
    def request_stop(*_):
        nonlocal interrupted
        interrupted = True
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    workers = [ctx.Process(target=worker, args=(args, rows, binding, stop))
               for _ in range(args.workers_per_gpu)]
    started = []
    deadline = time.monotonic() + args.work_seconds
    try:
        for process in workers:
            process.start()
            started.append(process)
        while any(p.is_alive() for p in started):
            if interrupted or time.monotonic() >= deadline or any(
                    p.exitcode not in (None, 0) for p in started):
                break
            time.sleep(.2)
    finally:
        stop.set()
        end = time.monotonic() + args.checkpoint_grace_seconds
        for process in started:
            process.join(timeout=max(0, end - time.monotonic()))
            if process.is_alive():
                process.kill()
                process.join()
    if any(p.exitcode != 0 for p in started):
        return 1
    # A deliberately time-limited worker slice is not a completed Job.
    if interrupted or time.monotonic() >= deadline:
        return 75
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--wandb-entity", required=True)
    parser.add_argument("--work-seconds", type=int, required=True)
    parser.add_argument("--checkpoint-grace-seconds", type=int, required=True)
    # The pool binding records the protocol, so pools of different protocols never mix.
    parser.add_argument("--protocol", choices=UNIFIED_PROTOCOLS, default=PROTOCOL)
    from infra.nrp.exp3_pilot2_resources import configure, options
    options(parser, WORKERS_PER_GPU, parallel=True)
    args = parser.parse_args()
    if min(args.work_seconds, args.checkpoint_grace_seconds) < 1:
        parser.error("time limits must be positive")
    if clean_source_commit() != args.source_commit:
        raise ValueError("source checkout not pinned")
    verify_source_compatibility(Path(__file__).resolve().parents[3], WRITER_COMMIT,
                                args.source_commit)
    rows = admit_population(args.parent_manifest, args.manifest_sha256)
    binding = dict(protocol=args.protocol, source_commit=args.source_commit,
                   manifest_sha256=args.manifest_sha256, wandb_entity=args.wandb_entity)
    configure(args)
    bind_pool(args.pool, binding)
    print("UNIFIED_ADMITTED", len(rows), flush=True)
    return supervise(args, rows, binding)


if __name__ == "__main__":
    raise SystemExit(main())
