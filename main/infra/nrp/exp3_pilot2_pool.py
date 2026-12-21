"""Run admitted Pilot 2 parents from an exclusive-lock pool on shared CephFS."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from importlib import import_module
import json
import multiprocessing
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from experiments.exp12.exp3_pilot2_design import (
    CHECKPOINT_UPDATES,
    NRP_WORKERS_PER_GPU,
    PARENTS,
)
from experiments.exp12.exp3_pilot2_parent import verified_parent_payload
from utils.atomic_io import atomic_write_text


def valid_digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value)


def identity(receipt):
    parent = receipt["parent"]
    regime = {"D2W512": "small", "D4W1536": "large"}.get(parent["architecture"])
    key = (parent["environment"], parent["seed"], regime)
    if type(key[1]) is not int or key not in PARENTS:
        raise ValueError(f"unexpected Pilot 2 parent identity: {key}")
    return key


def load_admissions(path, expected_sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError("Pilot 2 restore admissions digest mismatch")
    doc = json.loads(data)
    if doc["protocol"] != "exp3-pilot2-restore-v1":
        raise ValueError("incompatible Pilot 2 restore admissions protocol")
    receipts = {}
    for row in doc["receipts"]:
        key = identity(row)
        if key in receipts:
            raise ValueError(f"duplicate restore receipt: {key}")
        if row["type"] != "RESTORE_OK" or row["updates"] != CHECKPOINT_UPDATES:
            raise ValueError(f"parent has no exact Pilot 2 restore receipt: {key}")
        if not valid_digest(row["parent_source_commit"], 40) or any(
            not valid_digest(row[field])
            for field in (
                "config_sha256", "source_sha256", "checkpoint_sha256",
                "payload_sha256", "heldout_sha256",
            )
        ):
            raise ValueError(f"invalid Pilot 2 restore receipt digest: {key}")
        receipts[key] = row
    if not receipts:
        raise ValueError("no verified Pilot 2 parents admitted")
    return receipts


def data_path(root, value):
    path = (root / value).resolve(strict=True)
    if Path(value).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"Pilot 2 input is outside the data root: {value}")
    return path


def checkpoint_digest(checkpoint):
    """Hash all files in the selected restore directory, including actor state."""
    files = {}
    for path in sorted(checkpoint.rglob("*")):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError(f"unexpected checkpoint entry: {path}")
        if path.is_file():
            with path.open("rb") as stream:
                files[path.relative_to(checkpoint).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def restore_exact(receipt, data_root, restore):
    checkpoint = data_path(data_root, receipt["checkpoint"])
    heldout = data_path(data_root, receipt["heldout"])
    if not checkpoint.is_dir() or checkpoint_digest(checkpoint) != receipt["checkpoint_sha256"]:
        raise ValueError("Pilot 2 full checkpoint digest mismatch")
    reference = restore(receipt, checkpoint, heldout)
    try:
        payload = verified_parent_payload(
            checkpoint, heldout, reference, receipt["parent_source_commit"]
        )
        if (
            reference.parent != receipt["parent"]
            or reference.config_hash != receipt["config_sha256"]
            or reference.source_hash != receipt["source_sha256"]
            or reference.source_commit != receipt["parent_source_commit"]
            or reference.trainer.update_step != CHECKPOINT_UPDATES
            or set(reference.shadows) != {"small", "large"}
            or reference.heldout_sha != receipt["heldout_sha256"]
            or hashlib.sha256(payload).hexdigest() != receipt["payload_sha256"]
        ):
            raise ValueError("restored Pilot 2 state differs from the admission receipt")
        return reference
    except BaseException:
        reference.trainer.close()
        raise


@contextmanager
def try_claim(path):
    """The worker owns the lock until progress is saved or the process exits."""
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def write_record(path, record):
    atomic_write_text(path, json.dumps(record, sort_keys=True))
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def bind_pool(root, binding):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".pool.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        marker = root / "POOL.json"
        if marker.exists():
            if json.loads(marker.read_text()) != binding:
                raise ValueError("Pilot 2 pool source or restore admissions changed")
        else:
            write_record(marker, binding)


def work(root, receipts, binding, checkpoint_requested, run):
    while not checkpoint_requested():
        did_work = False
        for key, receipt in receipts.items():
            if checkpoint_requested():
                return
            output = root / f"{key[0]}_seed{key[1]}_reference_{key[2]}"
            output.mkdir(exist_ok=True)
            done = output / "DONE.json"
            expected = dict(binding, parent=receipt["parent"])
            with try_claim(output / ".claim.lock") as claimed:
                if not claimed:
                    continue
                elif done.exists():
                    if json.loads(done.read_text()) != expected:
                        raise ValueError(f"Pilot 2 completion binding mismatch: {output}")
                else:
                    print("CLAIMED", output.name, flush=True)
                    if not run(receipt, output, checkpoint_requested):
                        if not checkpoint_requested():
                            raise RuntimeError(f"Pilot 2 worker stopped before completion: {output}")
                        return
                    write_record(done, expected)
                    print("COMPLETED", output.name, flush=True)
                    did_work = True
        if not did_work:
            print("NO_UNCLAIMED_WORK", flush=True)
            return


def worker(args, receipts, binding, stop):
    from experiments.exp12.exp3_pilot2_runner import run_parent

    module, name = args.restore_hook.split(":", 1)
    restore = getattr(import_module(module), name)
    if not callable(restore):
        raise ValueError("Pilot 2 restore hook is not callable")

    def run(receipt, output, checkpoint_requested):
        reference = restore_exact(receipt, args.data_root, restore)
        try:
            run_binding = dict(
                receipt, parent=reference.parent, source_commit=args.source_commit
            )
            return run_parent(
                reference, run_binding, output, wandb_entity=args.wandb_entity,
                checkpoint_requested=checkpoint_requested,
            )
        finally:
            reference.trainer.close()
            scratch = getattr(reference, "_pilot2_scratch", None)
            if scratch is not None:
                scratch.cleanup()

    work(args.pool, receipts, binding, stop.is_set, run)


def supervise(args, receipts, binding):
    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    interrupted = False

    def request_stop(*_):
        nonlocal interrupted
        interrupted = True

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, request_stop)

    workers = [
        ctx.Process(target=worker, args=(args, receipts, binding, stop))
        for _ in range(args.workers_per_gpu)
    ]
    deadline = time.monotonic() + args.work_seconds
    started = []
    try:
        for process in workers:
            process.start()
            started.append(process)
        while any(process.is_alive() for process in started):
            if interrupted or time.monotonic() >= deadline or any(
                process.exitcode not in (None, 0) for process in started
            ):
                break
            time.sleep(0.2)
    finally:
        stop.set()
        grace_end = time.monotonic() + args.checkpoint_grace_seconds
        for process in started:
            process.join(timeout=max(0, grace_end - time.monotonic()))
            if process.is_alive():
                process.kill()
                process.join()
    return int(any(process.exitcode != 0 for process in started))


def clean_source_commit():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"]).strip():
        raise ValueError("Pilot 2 requires a clean, pinned source checkout")
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admissions", type=Path, required=True)
    parser.add_argument("--admissions-sha256", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--restore-hook", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--wandb-entity", required=True)
    parser.add_argument("--work-seconds", type=int, required=True)
    parser.add_argument("--checkpoint-grace-seconds", type=int, required=True)
    from infra.nrp.exp3_pilot2_resources import configure, options
    options(parser, NRP_WORKERS_PER_GPU, parallel=False)
    args = parser.parse_args()
    if args.work_seconds < 1 or args.checkpoint_grace_seconds < 1:
        parser.error("work and checkpoint grace must be positive")
    if not re.fullmatch(r"[\w.]+:\w+", args.restore_hook):
        parser.error("restore hook must use module:function syntax")
    if clean_source_commit() != args.source_commit:
        raise ValueError("Pilot 2 runner source differs from the requested commit")
    args.data_root = args.data_root.resolve(strict=True)
    receipts = load_admissions(args.admissions, args.admissions_sha256)
    print("ADMITTED", len(receipts), "MISSING", sorted(set(PARENTS) - receipts.keys()), flush=True)
    binding = {
        "admissions_sha256": args.admissions_sha256,
        "source_commit": args.source_commit,
        "restore_hook": args.restore_hook,
        "wandb_entity": args.wandb_entity,
    }
    configure(args)
    bind_pool(args.pool, binding)
    return supervise(args, receipts, binding)


if __name__ == "__main__":
    raise SystemExit(main())
