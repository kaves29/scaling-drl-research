"""Isolated CPU sharding experiment. Each shard recreates the tiny fixture."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch


def digest(rows):
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def shard(args):
    from infra.nrp import exp3_pilot2_profile as profile
    from experiments.exp12 import exp3_pilot2_runner as runner
    from experiments.exp12 import exp3_pilot2_unified as unified
    from experiments.exp12.exp3_pilot2_unified_contract import PROTOCOL_V1
    from tests import test_exp3_pilot2_unified_integration as fixture

    groups = runner._group_list()
    if args.balanced and args.workers == 4:
        # Separate the two matched pairs from the expensive capped groups.
        assignment = ((0, 1, 4), (2, 3, 5), (6, 8), (7, 9))
        groups = [groups[i] for i in assignment[args.index]]
    else:
        groups = groups[args.index :: args.workers]
    spans = []

    def assay(*a, **kw):
        start = time.monotonic()
        done = fixture.run_parent(*a, **kw, horizon=args.horizon, save_every=10)
        spans.append([start, time.monotonic()])
        return done

    root = args.root / str(args.index)
    ref = profile.fixture(root / "reference", args.task)
    try:
        with (
            patch.object(unified, "CHECKPOINT_COUNT", 2),
            patch("experiments.exp12.exp3_pilot2_unified_contract.CHECKPOINT_COUNT", 2),
            patch.object(runner, "_group_list", lambda: groups),
            patch.object(runner, "run_parent", assay),
            patch.object(runner, "FROZEN_GRADIENT_INTERVAL", 6),
            patch.object(runner, "RETURN_MARKERS", (args.horizon // 2, args.horizon)),
        ):
            if not unified.run_longitudinal(
                ref,
                root,
                source_commit=ref.source_commit,
                stop=lambda: False,
                wandb_entity=None,
                # Both short positions are assays; per-assay work is protocol-independent.
                protocol=PROTOCOL_V1,
            ):
                raise RuntimeError("incomplete shard")
        with (ref.root / "shadow_updates.jsonl").open() as stream:
            shadow = [json.loads(line) for line in stream]
        for row in shadow:
            del row["source_sha256"]
        receipt = dict(
            spans=spans,
            state=unified.training_fingerprint(ref)[1],
            heldout=ref.heldout_sha,
            shadow=digest(shadow),
            rows={k: digest(v) for k, v in fixture.rows(root).items()},
        )
        (root / "receipt.json").write_text(json.dumps(receipt))
    finally:
        ref.trainer.close()
        fixture.wandb.finish()


def bench(args, workers):
    with tempfile.TemporaryDirectory() as tmp:
        start = time.monotonic()
        procs = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    __spec__.name,
                    "--task",
                    args.task,
                    "--horizon",
                    str(args.horizon),
                    "--root",
                    tmp,
                    "--index",
                    str(i),
                    "--workers",
                    str(workers),
                    *(["--balanced"] if args.balanced else []),
                ]
            )
            for i in range(workers)
        ]
        if any([p.wait() for p in procs]):
            raise RuntimeError("CPU worker failed")
        elapsed = time.monotonic() - start
        receipts = [
            json.loads((Path(tmp) / str(i) / "receipt.json").read_text())
            for i in range(workers)
        ]
        rows = {k: v for item in receipts for k, v in item["rows"].items()}
        if len(rows) != 20 or sum(len(r["rows"]) for r in receipts) != 20:
            raise ValueError("missing or duplicate groups")
        proof = dict(groups=digest(rows))
        for key in ("state", "heldout", "shadow"):
            values = {r[key] for r in receipts}
            if len(values) != 1:
                raise ValueError(key)
            proof[key] = values.pop()
        # Independent shards have no barrier. Max duration is an optimistic
        # synchronized estimate. Span includes start skew between processes.
        spans = list(zip(*(r["spans"] for r in receipts)))
        print(
            json.dumps(
                dict(
                    workers=workers,
                    balanced=args.balanced,
                    wall=elapsed,
                    proof=proof,
                    setup_to_first=min(a for a, b in spans[0]) - start,
                    max_assay=[max(b - a for a, b in cp) for cp in spans],
                    assay_span=[
                        max(b for a, b in cp) - min(a for a, b in cp) for cp in spans
                    ],
                )
            ),
            flush=True,
        )
        return proof


if __name__ == "__main__":
    if (
        os.environ.get("JAX_PLATFORMS") != "cpu"
        or os.environ.get("WANDB_MODE") != "offline"
    ):
        sys.exit("Require JAX_PLATFORMS=cpu and WANDB_MODE=offline")
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="dog-run")
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    if args.root:
        shard(args)
    else:
        expected = bench(args, 1)
        for workers in ((4,) if args.balanced else (2, 4)):
            if bench(args, workers) != expected:
                raise ValueError("serial parity failed")
