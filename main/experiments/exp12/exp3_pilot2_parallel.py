"""Spawn isolated branch groups from a private, read-only assay snapshot."""

import json
from contextlib import nullcontext
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile
import time
from types import SimpleNamespace

import cloudpickle


# Minimax shards over historical per-group spans (dog, humanoid, key; round 5).
# Group order is _group_list(). Results never depend on the sharding.
SHARDS = {
    2: ((0, 3, 4, 7, 8), (1, 2, 5, 6, 9)),
    3: ((0, 6, 9), (1, 2, 4, 7), (3, 5, 8)),
    4: ((0, 1, 6), (2, 3), (4, 5, 8), (7, 9)),
}


def partition(groups, count):
    if not 1 <= count <= len(groups):
        raise ValueError("invalid group process count")
    if count in SHARDS and len(groups) == 10:
        return [[groups[i] for i in shard] for shard in SHARDS[count]]
    return [groups[i::count] for i in range(count)]


def _snapshot(reference):
    from .online_exp2_pilot import _clone_agent

    trainer = reference.trainer
    agent, sac = _clone_agent(trainer, reference.shadows["small"])
    # No parent replay, logger, environment, tokens or shadow fresh parameters.
    return SimpleNamespace(
        cfg=reference.cfg,
        parent=reference.parent,
        checks=reference.checks,
        update_budget=reference.update_budget,
        heldout_path=reference.heldout_path,
        heldout_sha=reference.heldout_sha,
        trainer=SimpleNamespace(
            agent=agent,
            _sac_agent=sac,
            update_counter=trainer.update_counter,
            update_step=trainer.update_step,
        ),
        shadows={
            k: SimpleNamespace(critic=v.critic, target=v.target)
            for k, v in reference.shadows.items()
        },
    )


def _child(snapshot, binding, output, groups, stop, parent_pid, options):
    interrupted = False

    def interrupt(*_):
        nonlocal interrupted
        interrupted = True

    def requested():
        return interrupted or stop.is_set() or os.getppid() != parent_pid

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupt)
    from .precision import set_matmul_precision, configure_compilation_cache
    from .exp3_pilot2_runner import run_parent

    set_matmul_precision()
    if os.environ.get("EXP12_JAX_CACHE_ROOT"):
        configure_compilation_cache()
    if requested():
        stop.set()
        return
    with open(snapshot, "rb") as stream:
        reference = cloudpickle.load(stream)
    spot = os.getenv("PILOT2_SPOT_DIR")
    if spot:
        from infra.nrp.exp3_pilot2_spot import diagnostics
    with diagnostics() if spot else nullcontext() as stats:
        if not run_parent(
            reference,
            binding,
            output,
            groups=groups,
            checkpoint_requested=requested,
            wandb_entity=None,
            **options,
        ):
            stop.set()
    if spot:
        (Path(spot) / f"child-{os.getpid()}.json").write_text(
            json.dumps(stats, allow_nan=False)
        )


def run_parallel(
    reference,
    binding,
    output,
    *,
    processes,
    checkpoint_requested,
    wandb_entity,
    **options,
):
    from .exp3_pilot2_runner import _group_list, run_parent

    ctx = multiprocessing.get_context("spawn")
    stop = ctx.Event()
    children = []
    if checkpoint_requested():
        return False
    with tempfile.TemporaryDirectory(prefix="pilot2-assay-") as tmp:
        snapshot = Path(tmp) / "input"
        with snapshot.open("wb") as stream:
            cloudpickle.dump(_snapshot(reference), stream, protocol=5)
        # Reuse the resident parent context for one shard. In particular a
        # 20 GB card cannot budget a third, idle parent context.
        own, *others = partition(_group_list(), processes)

        def requested():
            if checkpoint_requested() or any(
                p.exitcode not in (None, 0) for p in children
            ):
                stop.set()
            return stop.is_set()

        try:
            for groups in others:
                if checkpoint_requested() or stop.is_set():
                    stop.set()
                    break
                p = ctx.Process(
                    target=_child,
                    args=(
                        snapshot,
                        binding,
                        output,
                        groups,
                        stop,
                        os.getpid(),
                        options,
                    ),
                )
                p.start()
                children.append(p)
            if not requested():
                if not run_parent(
                    reference,
                    binding,
                    output,
                    groups=own,
                    checkpoint_requested=requested,
                    wandb_entity=None,
                    **options,
                ):
                    stop.set()
            while any(p.is_alive() for p in children):
                if (
                    checkpoint_requested()
                    or stop.is_set()
                    or any(p.exitcode not in (None, 0) for p in children)
                ):
                    stop.set()
                    break
                time.sleep(0.1)
        finally:
            stopping = stop.is_set()
            stop.set()
            deadline = time.monotonic() + min(
                840, int(os.getenv("PILOT2_CHILD_GRACE", "840"))
            )
            for p in children:
                p.join(max(0, deadline - time.monotonic()))
                if p.is_alive():
                    p.kill()
                    p.join()
        if any(p.exitcode for p in children):
            raise RuntimeError(
                "branch child failed; resume from committed journal pointers"
            )
        if stopping or checkpoint_requested():
            return False
    # Verify completion in canonical group order. Never train missing groups here.
    if not run_parent(
        reference,
        binding,
        output,
        checkpoint_requested=lambda: True,
        wandb_entity=wandb_entity,
        **options,
    ):
        raise ValueError("incomplete parallel journal")
    return True
