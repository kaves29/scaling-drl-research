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
    while True:
        item = claim_next(list(by_root), complete)
        if item is None:
            print("NO_UNCLAIMED_WORK", flush=True)
            return 0
        root, lock = item
        print("STARTED", root.name, flush=True)
        with lock, (root / "process.log").open("ab") as log:
            code = subprocess.call(
                [sys.executable, "-m", "experiments.exp12.official_exp2", "--output", str(root),
                 "--identity", json.dumps(by_root[root])],
                cwd=main_dir, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
        if code != 0:
            # Leave the run resumable; stop this worker rather than skipping ahead.
            print("FAILED", root.name, code, flush=True)
            return code
        print("COMPLETED" if complete(root) else "STOPPED", root.name, flush=True)
        if not complete(root):
            return 75


if __name__ == "__main__":
    sys.exit(main())
