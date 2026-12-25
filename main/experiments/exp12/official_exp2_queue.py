"""Ordered official Exp2 run list and a block-ordered claim queue."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

ENVIRONMENT_ORDER = (
    "dog-run", "humanoid-run", "myo-key-turn", "myo-pen-twirl", "myo-pose-hard",
    "swimmer-swimmer15", "hopper-hop", "dog-trot", "humanoid-walk", "humanoid-stand",
)
SEEDS = tuple(range(1, 11))
REGIMES = ("reference_small", "reference_large")


def schedule(environment):
    """Exp1 raw-step budget (scripts/check_exp12_campaign_inventory.budget) and
    20 evenly spaced checkpoints; action_repeat=2, so interactions = raw // 2."""
    if environment not in ENVIRONMENT_ORDER:
        raise ValueError("environment outside the official Exp2 run list")
    budget = 500_000 if environment in ("swimmer-swimmer15", "hopper-hop") else 1_000_000
    raw = [budget * i // 20 for i in range(1, 21)]
    return {"reference_raw_steps": budget, "training_interactions": budget // 2,
            "checkpoint_raw_steps": raw, "checkpoint_steps": [x // 2 for x in raw]}


def identities(blocks=None):
    """Environment blocks in owner order; within a block, seed-major then regime."""
    return [{"environment": env, "seed": seed, "reference_regime": regime}
            for env in ENVIRONMENT_ORDER[:blocks] for seed in SEEDS for regime in REGIMES]


def run_name(identity):
    return f"{identity['environment']}_seed{identity['seed']}_{identity['reference_regime']}"


def try_claim(path):
    lock = path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def claim_next(roots, complete):
    """roots are block-ordered. A later block is reached only after every earlier
    run is complete or locked, so block k+1 never starts before block k is claimed."""
    for root in roots:
        if complete(root):
            continue
        root.mkdir(parents=True, exist_ok=True)
        lock = try_claim(root / ".claim.lock")
        if lock is None:
            continue
        if complete(root):
            lock.close()
            continue
        return root, lock
    return None


def complete(root):
    return (root / "analysis.json").is_file()


MAX_FAILURES = 3


def failures(root, slice_id):
    """Failures in this slice only, so a skipped run is retried by the next slice."""
    path = root / f".failures-{slice_id}"
    return len(path.read_text().splitlines()) if path.is_file() else 0


def work(roots, launch, slice_id):
    """Claim runs until none is available; a failure never stops the worker.
    A run that exits nonzero or incomplete 3 times in this slice is skipped; its state is kept."""
    done = lambda root: complete(root) or failures(root, slice_id) >= MAX_FAILURES
    while True:
        item = claim_next(roots, done)
        if item is None:
            print("NO_UNCLAIMED_WORK", flush=True)
            return 0
        root, lock = item
        print("STARTED", root.name, flush=True)
        with lock:
            code = launch(root)
            if code == 0 and complete(root):
                print("COMPLETED", root.name, flush=True)
                continue
            with (root / f".failures-{slice_id}").open("a") as record:
                record.write(f"{code}\n")
            count = failures(root, slice_id)
            print("FAILED", root.name, code, count, flush=True)
            if count >= MAX_FAILURES:
                print("SKIPPED", root.name, flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=len(ENVIRONMENT_ORDER),
                        help="limit the queue to the first N environment blocks")
    parser.add_argument("--list", action="store_true", help="print the run list and exit")
    args = parser.parse_args()
    if not 1 <= args.blocks <= len(ENVIRONMENT_ORDER):
        raise ValueError("blocks must be in 1..10")
    rows = identities(args.blocks)
    if args.list:
        for row in rows:
            print(json.dumps(row, sort_keys=True))
        return 0
    results = args.results.resolve()
    by_root = {results / run_name(row): row for row in rows}
    main_dir = Path(__file__).resolve().parents[2]

    def launch(root):
        with (root / "process.log").open("ab") as log:
            return subprocess.call(
                [sys.executable, "-m", "experiments.exp12.official_exp2", "--output", str(root),
                 "--identity", json.dumps(by_root[root])],
                cwd=main_dir, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())

    slice_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("HOSTNAME", "local")
    return work(list(by_root), launch, slice_id)

if __name__ == "__main__":
    sys.exit(main())
