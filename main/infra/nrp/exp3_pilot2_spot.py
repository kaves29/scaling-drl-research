"""Isolated one-assay-position comparison. Run outside the production worker pool."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
import hashlib
import inspect
import json
import os
import subprocess
import threading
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


def scientific_records(root, position=1):
    from experiments.exp12.exp3_pilot2_journal import BranchJournal

    results = {}
    for pointer in sorted(root.glob(f"checkpoint-{position:02d}-*/*/LATEST.json")):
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


@contextmanager
def diagnostics():
    """Inclusive host wall times. Capture the original failing KL without retry."""
    from experiments.exp12 import exp3_pilot2_controls as controls
    from experiments.exp12 import exp3_pilot2_runner as runner
    from experiments.exp12 import exp3_pilot2_unified as unified

    counts, seconds, failures = Counter(), Counter(), Counter()
    first = {}
    original = controls._kl
    corrections = Counter()
    negatives = {}
    active = [None]

    def checked(evaluate, fraction):
        def observed(value):
            active[0] = value
            result = evaluate(value)
            if not (0 <= result < float("inf")):
                failures[str(value)] += 1
                first.setdefault(str(value), str(result))
            return result

        return original(observed, fraction)

    def timed(name, call):
        def run(*args, **kwargs):
            start = time.monotonic()
            result = call(*args, **kwargs)
            duration = time.monotonic() - start
            counts[name] += 1
            seconds[name] += duration
            if counts[name] == 1:
                seconds[name + "_first"] = duration
            return result

        return run

    with ExitStack() as stack:
        stack.enter_context(patch.object(controls, "_kl", checked))
        kl_module = sys.modules.get("experiments.exp12.exp3_pilot2_kl")
        if hasattr(kl_module, "_verify_negative"):
            verify = kl_module._verify_negative

            def audited(value, old, candidate):
                result = verify(value, old, candidate)
                key = str(active[0])
                negatives.setdefault(key, dict(raw=str(value), recomputed=str(result)))
                corrections[key] += int(result >= 0)
                return result

            stack.enter_context(patch.object(kl_module, "_verify_negative", audited))
        for obj, name in [
            (unified, "shadow_step"),
            (unified, "evaluate_checkpoint"),
            (runner.Branch, "collect"),
            (runner, "update_group"),
            (runner.BranchJournal, "save"),
            (runner, "gradient_diagnostics"),
        ]:
            stack.enter_context(
                patch.object(obj, name, timed(name, getattr(obj, name)))
            )
        yield dict(
            calls=counts,
            inclusive_seconds=seconds,
            invalid_by_fraction=failures,
            first_invalid_value=first,
            negative_examples=negatives,
            recovered_by_fraction=corrections,
        )


@contextmanager
def monitor(inventory):
    stop = threading.Event()
    samples = [inventory()]
    errors = []

    def sample():
        while not stop.is_set():
            try:
                samples.append(inventory())
            except Exception as e:
                errors.append(type(e).__name__)
            stop.wait(1)

    thread = threading.Thread(target=sample)
    thread.start()
    stats = {}
    try:
        yield stats
    finally:
        stop.set()
        thread.join()
        if not samples:
            raise RuntimeError("GPU metrics unavailable")
        for i, gpu in enumerate(zip(*samples)):
            busy = [x["utilization"] for x in gpu if x["utilization"] is not None]
            stats[str(i)] = dict(
                name=gpu[0]["name"],
                samples=len(gpu),
                errors=len(errors),
                peak_used_mib=max(x["used_mib"] for x in gpu),
                mean_busy_pct=sum(busy) / len(busy) if busy else None,
            )


def paired(args):
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    receipts = []
    for mode in ("serial", "parallel"):
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            str(args.manifest),
            args.sha256,
            args.environment,
            args.regime,
            str(root / mode),
            "--seed",
            str(args.seed),
            "--trial",
            mode,
            "--branch-processes",
            str(args.branch_processes),
            "--cpu-count",
            str(args.cpu_count),
            "--protocol",
            args.protocol,
            "--position",
            str(args.position),
        ]
        if args.shared_prefix:
            cmd.append("--shared-prefix")
        subprocess.run(cmd, check=True)
        receipts.append(json.loads((root / mode / "receipt.json").read_text()))
    for key in ("binding", "commit", "protocol", "position", "heldout", "records", "training",
                "health"):
        if receipts[0][key] != receipts[1][key]:
            raise ValueError("parallel comparison failed: " + key)
    print("PARITY_MATCH", [(r["processes"], r["seconds"], r["gpu"]) for r in receipts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("environment")
    parser.add_argument("regime", choices=("small", "large"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, choices=(1, 2), default=1)
    parser.add_argument("--compare", type=Path)
    control = parser.add_mutually_exclusive_group()
    control.add_argument(
        "--round2", action="store_true", help="use d1c7fd76 as control"
    )
    control.add_argument(
        "--round1", action="store_true", help="use ff0823e5 as control"
    )
    parser.add_argument("--shared-prefix", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument(
        "--trial", choices=("serial", "parallel"), help=argparse.SUPPRESS
    )
    parser.add_argument("--branch-processes", type=int, default=4)
    parser.add_argument("--cpu-count", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--protocol", default="exp3-pilot2-unified-v2-5assay")
    # Critic training runs through every earlier position; later positions take longer.
    parser.add_argument("--position", type=int, default=1)
    args = parser.parse_args()
    if (args.paired or args.trial == "parallel") and args.branch_processes < 2:
        parser.error("parallel qualification requires at least two processes")
    if args.paired:
        if args.compare or args.trial or args.round1 or args.round2:
            parser.error("paired mode uses the current checkout for both trials")
        return paired(args)
    if args.trial and args.compare:
        parser.error("a trial cannot use a prior receipt")
    if args.shared_prefix and not (args.compare or args.trial):
        parser.error("prefix reuse is candidate-only")
    os.environ["PILOT2_SHARED_PREFIX"] = "1" if args.shared_prefix else "0"
    os.environ["WANDB_MODE"] = "disabled"
    sys.path.insert(0, str(Path.cwd()))
    sys.path.append(str(Path(__file__).resolve().parent))
    from exp3_pilot2_resources import configure, inventory

    args.workers_per_gpu = 1
    args.parallel_branches = args.trial == "parallel"
    configure(args)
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

    try:
        from experiments.exp12.exp3_pilot2_unified_contract import assay_positions

        if args.position not in assay_positions(args.protocol):
            parser.error("position is not an assay position of this protocol")
    except ImportError:
        pass  # pre-protocol baseline checkout: position 1 only, checked below
    commit = clean_source_commit()
    verify_source_compatibility(Path.cwd().parent, WRITER_COMMIT, commit)
    baseline = "dff6d89b1a658c16940e5b624fbd09029176c3c1"
    if args.round1:
        baseline = "ff0823e5da300f162f0e86bcdd4a67e51e758437"
    if args.round2:
        baseline = "d1c7fd76ff82ce4580ace896f0680eec89569b7e"
    if not args.trial and not args.compare and commit != baseline:
        parser.error("collect the pinned baseline first")
    if jax.default_backend() != "gpu":
        parser.error("GPU backend required")
    set_matmul_precision()
    if os.getenv("EXP12_JAX_CACHE_ROOT"):
        from experiments.exp12.precision import configure_compilation_cache

        configure_compilation_cache()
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
        if (
            before["commit"] != baseline
            or before["binding"] != binding
            or before.get("shared_prefix", False)
        ):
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
            return len(ref.trainer.extra_state.get(unified.COMPLETED, ())) >= args.position

        setup = time.monotonic() - start
        if args.trial == "parallel":
            os.environ["PILOT2_SPOT_DIR"] = str(root)
        # Pre-protocol baseline checkouts (dff6d89b, ff0823e5, d1c7fd76) take no protocol.
        extra = {}
        if "protocol" in inspect.signature(unified.run_longitudinal).parameters:
            extra["protocol"] = args.protocol
        elif args.position != 1:
            parser.error("baseline checkouts support only the first position")
        with diagnostics() as stats, monitor(inventory) as gpu:
            finished = unified.run_longitudinal(
                ref, root, source_commit=commit, stop=stop, wandb_entity=None, **extra
            )
        elapsed = time.monotonic() - start
        if finished or ref.trainer.extra_state[unified.COMPLETED] != ref.checks[:args.position]:
            raise ValueError("expected critic positions through the selected assay")
        receipt = dict(
            commit=commit,
            protocol=args.protocol,
            position=args.position,
            shared_prefix=args.shared_prefix,
            binding=binding,
            setup_seconds=setup,
            diagnostics=stats,
            processes=int(os.environ["PILOT2_PROCESSES"]),
            gpu=gpu,
            health={
                p.parent.name: json.loads(p.read_text()).get("health")
                for p in root.glob("checkpoint-*/*/LATEST.json")
            },
            children=[
                json.loads(p.read_text()) for p in sorted(root.glob("child-*.json"))
            ],
            seconds=elapsed,
            records=scientific_records(root, args.position),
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
        if stats["invalid_by_fraction"] or any(
            (h or {}).get("flagged") for h in receipt["health"].values()
        ):
            print("WARNING: invalid KL, review receipt before scientific use")
        print(path, elapsed, args.trial or ("matched" if args.compare else "baseline"))
    finally:
        ref.trainer.close()


if __name__ == "__main__":
    main()
