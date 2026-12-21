"""Pod resource accounting. Estimates are admission limits, not VRAM enforcement."""

import json
import os
import subprocess

MIN_MIB = 19074  # 20 decimal GB
CONTEXT_MIB = 8488  # 8.9 decimal GB, owner estimate for a single parent


def inventory():
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    )
    cards = []
    for row in result.splitlines():
        name, total, used, busy = row.rsplit(", ", 3)
        cards.append(
            dict(
                name=name,
                total_mib=int(total),
                used_mib=int(used),
                utilization=int(busy) if busy.isdigit() else None,
            )
        )
    if not cards or min(c["total_mib"] for c in cards) < MIN_MIB:
        raise ValueError("Pilot 2 requires at least 20 GB per visible GPU")
    return cards


def layout(memory_mib, cpus, workers, processes=1):
    """Parent runs shard zero, so each shard has one context. Reserve 7%."""
    if memory_mib < MIN_MIB or min(cpus, workers, processes) < 1 or processes > 10:
        raise ValueError("invalid Pilot 2 resource request")
    slots = memory_mib * 93 // (100 * CONTEXT_MIB)
    if processes > 1:
        processes = min(processes, slots, cpus)
        if processes < 2:
            raise ValueError(
                "insufficient capacity for isolated children; use serial mode"
            )
    contexts = processes
    workers = min(workers, slots // contexts, max(1, cpus // 6), cpus // contexts)
    if not workers:
        raise ValueError("insufficient worker capacity")
    return workers, processes, 0.93 / (workers * contexts)


def configure(args):
    cards = inventory()
    workers, processes, fraction = layout(
        min(c["total_mib"] for c in cards),
        args.cpu_count,
        args.workers_per_gpu,
        args.branch_processes if args.parallel_branches else 1,
    )
    args.workers_per_gpu = workers
    os.environ.pop("XLA_CLIENT_MEM_FRACTION", None)
    os.environ.update(
        PILOT2_CHILD_GRACE=str(
            max(1, getattr(args, "checkpoint_grace_seconds", 900) - 60)
        ),
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        XLA_PYTHON_CLIENT_MEM_FRACTION=str(fraction),
        PILOT2_PROCESSES=str(processes),
        PILOT2_HARDWARE=json.dumps(cards),
    )
    print("PILOT2_LAYOUT", cards, workers, processes, fraction, flush=True)


def options(parser, default, parallel=False):
    parser.add_argument("--workers-per-gpu", type=int, default=default)
    parser.add_argument(
        "--cpu-count",
        type=int,
        default=len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1,
    )
    if parallel:
        parser.add_argument("--parallel-branches", action="store_true")
        parser.add_argument("--branch-processes", type=int, default=4)
    else:
        parser.set_defaults(parallel_branches=False, branch_processes=1)
