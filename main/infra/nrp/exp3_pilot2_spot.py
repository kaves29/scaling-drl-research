"""Isolated first-checkpoint comparison. Run outside the production worker pool."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def digest_rows(rows):
    digest = hashlib.sha256()
    n = 0
    for n, row in enumerate(rows, 1):
        digest.update(json.dumps(row, sort_keys=True, allow_nan=False).encode() + b"\n")
    if not n:
        raise ValueError("missing records")
    return n, digest.hexdigest()


def scientific_records(root):
    from experiments.exp12.exp3_pilot2_journal import BranchJournal

    results = {}
    for pointer in sorted(root.glob("checkpoint-*/*/LATEST.json")):
        binding = json.loads(pointer.read_text())["binding"]
        journal = BranchJournal(pointer.parent, binding)
        if not journal.restore()["complete"]:
            raise ValueError("incomplete group")
        results[pointer.parent.name] = digest_rows(journal.rows())
    if len(results) != 10:
        raise ValueError("expected eight single and two matched groups")
    with (root / "reference/shadow_updates.jsonl").open() as stream:

        def normalized():
            for line in stream:
                row = json.loads(line)
                row.pop("source_sha256")
                yield row

        results["shadow"] = digest_rows(normalized())
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("environment")
    parser.add_argument("regime", choices=("small", "large"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=(1, 2), default=1)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--round1", action="store_true", help="use ff0823e5 as control")
    parser.add_argument("--shared-prefix", action="store_true")
    args = parser.parse_args()
    if args.shared_prefix and not args.compare:
        parser.error("prefix reuse is candidate-only")
    os.environ["PILOT2_SHARED_PREFIX"] = "1" if args.shared_prefix else "0"
    os.environ["WANDB_MODE"] = "disabled"
    sys.path.insert(0, str(Path.cwd()))
    import jax
    import jaxlib
    from infra.nrp.exp3_pilot2_pool import clean_source_commit
    from infra.nrp.exp3_pilot2_unified_pool import admit_population
    from experiments.exp12.exp3_pilot2_restore import (
        WRITER_COMMIT,
        verify_source_compatibility,
    )
    from experiments.exp12 import exp3_pilot2_unified as unified
    from experiments.exp12.precision import set_matmul_precision
    from experiments.exp12.replay_exp2_heldout import HeldoutReplayPilot
    from experiments.exp12.replay_exp2_pilot import compose_replay_config

    commit = clean_source_commit()
    verify_source_compatibility(Path.cwd().parent, WRITER_COMMIT, commit)
    baseline = "dff6d89b1a658c16940e5b624fbd09029176c3c1"
    if args.round1:
        baseline = "ff0823e5da300f162f0e86bcdd4a67e51e758437"
    if not args.compare and commit != baseline:
        parser.error("collect the pinned baseline first")
    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        parser.error("one approved visible GPU required")
    set_matmul_precision()
    row = admit_population(args.manifest, args.sha256)[
        args.environment, args.seed, args.regime
    ]
    identity = row["identity"]
    binding = dict(
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        identity=identity,
        manifest=args.sha256,
    )
    if args.compare and commit == baseline:
        parser.error("candidate must differ from the baseline")
    if args.compare:
        before = json.loads(args.compare.read_text())
        if (before["commit"] != baseline or before["binding"] != binding
                or before.get("shared_prefix", False)):
            parser.error("incompatible comparison baseline")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    ref = HeldoutReplayPilot(
        compose_replay_config(identity),
        str(root / "reference"),
        args.manifest,
        identity,
        checkpoint_count=15,
    )
    try:
        if ref.parent != row["parent"]:
            raise ValueError("parent changed after admission")

        def stop():
            return bool(ref.trainer.extra_state.get(unified.COMPLETED))

        finished = unified.run_longitudinal(
            ref, root, source_commit=commit, stop=stop, wandb_entity=None
        )
        elapsed = time.monotonic() - start
        if finished or ref.trainer.extra_state[unified.COMPLETED] != [ref.checks[0]]:
            raise ValueError("expected exactly one committed checkpoint")
        receipt = dict(
            commit=commit,
            shared_prefix=args.shared_prefix,
            binding=binding,
            seconds=elapsed,
            records=scientific_records(root),
            training=unified.training_fingerprint(ref),
            heldout=ref.heldout_sha,
        )
        path = root / "receipt.json"
        path.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False))
        result = json.loads(path.read_text())
        if args.compare and any(
            before[k] != result[k] for k in ("records", "training", "heldout")
        ):
            raise ValueError("record or training fingerprint mismatch")
        print(path, elapsed, "matched" if args.compare else "baseline")
    finally:
        ref.trainer.close()


if __name__ == "__main__":
    main()
