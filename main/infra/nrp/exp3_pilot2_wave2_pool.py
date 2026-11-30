"""Separate Wave 2 shared pool: prepare and run each missing parent once."""
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import signal
import time

from experiments.exp12.exp3_pilot2_design import NRP_WORKERS_PER_GPU
from experiments.exp12.exp3_pilot2_restore import WRITER_COMMIT, verify_source_compatibility
from experiments.exp12.exp3_pilot2_wave2_plan import parent_key
from infra.nrp.exp3_pilot2_pool import bind_pool, clean_source_commit, work


def load_plan(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Wave 2 plan hash mismatch")
    doc = json.loads(raw)
    if doc["protocol"] != "exp3-pilot2-wave2-plan-v1":
        raise ValueError("Wrong Wave 2 plan protocol")
    result = {}
    for row in doc["rows"]:
        key = parent_key(row["parent"])
        expected = f"{key[0]}_seed{key[1]}_reference_{key[2]}"
        if row["run"] != expected or row["identity"] != dict(
            environment=key[0], seed=key[1], reference_regime="reference_" + key[2]
        ) or key in result:
            raise ValueError("Invalid or duplicate Wave 2 identity")
        result[key] = row
    if not result:
        raise ValueError("No compatible parents in Wave 2 plan")
    return result


def worker(args, rows, binding, stop):
    from experiments.exp12.exp3_pilot2_wave2_prepare import prepare_and_run

    def run(row, output, stopping):
        return prepare_and_run(row, output, binding, stopping, args.wandb_entity)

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
               for _ in range(NRP_WORKERS_PER_GPU)]
    started = []
    deadline = time.monotonic() + args.work_seconds
    try:
        for p in workers:
            p.start()
            started.append(p)
        while any(p.is_alive() for p in started):
            if interrupted or time.monotonic() >= deadline or any(
                p.exitcode not in (None, 0) for p in started
            ):
                break
            time.sleep(.2)
    finally:
        stop.set()
        end = time.monotonic() + args.checkpoint_grace_seconds
        for p in started:
            p.join(timeout=max(0, end - time.monotonic()))
            if p.is_alive():
                p.kill()
                p.join()
    return int(any(p.exitcode != 0 for p in started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--wandb-entity", required=True)
    parser.add_argument("--work-seconds", type=int, required=True)
    parser.add_argument("--checkpoint-grace-seconds", type=int, required=True)
    args = parser.parse_args()
    if min(args.work_seconds, args.checkpoint_grace_seconds) < 1:
        parser.error("Time limits must be positive")
    if clean_source_commit() != args.source_commit:
        raise ValueError("Wave 2 checkout is not pinned")
    verify_source_compatibility(Path(__file__).resolve().parents[3],
                                WRITER_COMMIT, args.source_commit)
    rows = load_plan(args.plan, args.plan_sha256)
    binding = dict(protocol="exp3-pilot2-wave2-v1", plan_sha256=args.plan_sha256,
                   source_commit=args.source_commit, wandb_entity=args.wandb_entity)
    bind_pool(args.pool, binding)
    print("WAVE2_ADMITTED", len(rows), flush=True)
    return supervise(args, rows, binding)


if __name__ == "__main__":
    raise SystemExit(main())
