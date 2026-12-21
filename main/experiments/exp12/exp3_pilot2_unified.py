"""One fresh Exp1 replay trajectory with 15 critic positions and protocol-selected Pilot 2 assays."""
import hashlib
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

from .exp3_pilot2_unified_contract import (
    CHECKPOINT_COUNT, PROTOCOL_V1, UNIFIED_PROTOCOLS, assay_positions, validate_progress)

COMPLETED = "exp3_pilot2_completed"
PENDING = "exp3_pilot2_pending"
LOG_BYTES = "exp3_pilot2_log_bytes"
PROTOCOL_KEY = "exp3_pilot2_protocol"


@contextmanager
def disabled_reference_logger():
    # The source trainer must initialize/restore its logger bookkeeping. It
    # must not create an Exp2 W&B experiment or interfere with Pilot A/B/C.
    import wandb
    old = os.environ.get("WANDB_MODE")
    os.environ["WANDB_MODE"] = "disabled"
    try:
        yield
    finally:
        wandb.finish()
        if old is None:
            os.environ.pop("WANDB_MODE", None)
        else:
            os.environ["WANDB_MODE"] = old


def save_progress(reference, stream):
    stream.flush()
    os.fsync(stream.fileno())
    reference.trainer.extra_state[LOG_BYTES] = os.fstat(stream.fileno()).st_size
    reference.save()


def shadow_step(reference, stream, fixed_actor_hash):
    trainer = reference.trainer
    reference._check_resource_cap()
    batch, indices = trainer.buffer.sample(return_indices=True)
    reference._shadow_updates(
        trainer, {k: v[None] for k, v in batch.items()}, indices[None],
        None, compiled=True, fixed_actor_hash=fixed_actor_hash, log_stream=stream)
    trainer.update_step += 1


def training_fingerprint(reference):
    import flax.serialization
    from .online_exp2_pilot import _reference_state
    state = dict(shadows={k: dict(critic=v.critic, target=v.target,
                                  fresh_params=v.fresh_params, updates=v.updates)
                          for k, v in reference.shadows.items()},
                 key=reference.key,
                 diagnostic_rng=json.dumps(reference.diagnostic_rng.bit_generator.state))
    return (_reference_state(reference.trainer),
            hashlib.sha256(flax.serialization.to_bytes(state)).hexdigest())


def evaluate_checkpoint(reference, state, output, source_commit, stop, wandb_entity, protocol):
    import numpy as np
    from .exp3_pilot2_parent import verified_parent_payload
    from .exp3_pilot2_runner import run_parent
    from infra.nrp.exp3_pilot2_pool import checkpoint_digest

    step = reference.trainer.update_step
    verified_parent_payload(state, reference.heldout_path, reference, source_commit,
                            expected_updates=step)
    binding = dict(protocol=protocol, source_commit=source_commit, parent=reference.parent,
                   checkpoint_sha256=checkpoint_digest(state), heldout_sha256=reference.heldout_sha,
                   checkpoint_index=reference.checks.index(step) + 1,
                   offline_critic_updates=step, critic_update_budget=reference.update_budget,
                   normalized_progress=step / reference.update_budget,
                   provenance="fresh_exp1_replay")
    before = training_fingerprint(reference)
    np_rng, py_rng = np.random.get_state(), random.getstate()
    try:
        processes = int(os.getenv("PILOT2_PROCESSES", "1"))
        if processes > 1:
            from .exp3_pilot2_parallel import run_parallel
            done = run_parallel(reference, binding, output, processes=processes,
                                wandb_entity=wandb_entity, checkpoint_requested=stop)
        else:
            done = run_parent(reference, binding, output, wandb_entity=wandb_entity,
                              checkpoint_requested=stop)
    finally:
        np.random.set_state(np_rng)
        random.setstate(py_rng)
    if training_fingerprint(reference) != before:
        raise ValueError("Pilot 2 changed its parent training state")
    return done


def run_longitudinal(reference, output, *, source_commit, stop, wandb_entity, protocol,
                     save_interval=120):
    """Return True only after all 15 critic positions, the protocol's assays
    and the final train-state commit."""
    import flax.serialization
    from .state import latest_state_dir
    from .online_exp2_pilot import _reference_state

    root = reference.root
    trainer = reference.trainer
    if reference.source_commit != source_commit or len(reference.checks) != CHECKPOINT_COUNT:
        raise ValueError("unified source or schedule mismatch")
    if protocol not in UNIFIED_PROTOCOLS:
        raise ValueError("unknown unified Pilot 2 protocol")
    assays = assay_positions(protocol)
    latest = latest_state_dir(root / "state")
    with disabled_reference_logger():
        if latest is None:
            trainer._attach_logger()
        else:
            reference.restore(latest)
    extra = trainer.extra_state
    # A restart must never switch assay schedule within one parent trajectory.
    # V1 states never stored the key, so V1 saved state stays byte-compatible.
    saved = extra.get(PROTOCOL_KEY, PROTOCOL_V1 if latest is not None else protocol)
    if saved != protocol:
        raise ValueError("parent state belongs to another Pilot 2 protocol")
    if protocol != PROTOCOL_V1:
        extra[PROTOCOL_KEY] = protocol
    completed = list(extra.get(COMPLETED, []))
    pending = extra.get(PENDING)
    validate_progress(reference.checks, trainer.update_step, completed, pending)
    fixed = _reference_state(trainer)
    fixed_actor_hash = hashlib.sha256(
        flax.serialization.to_bytes(trainer._sac_agent.actor.params)).hexdigest()
    # A crash after appending rows but before the parent state commit must not
    # produce duplicate update histories. The saved offset is authoritative.
    path = root / "shadow_updates.jsonl"
    if not path.exists():
        if extra.get(LOG_BYTES, 0):
            raise ValueError("missing committed shadow log")
        path.touch()
    with path.open("r+b") as binary:
        size = extra.get(LOG_BYTES, 0)
        if size > os.fstat(binary.fileno()).st_size:
            raise ValueError("truncated committed shadow log")
        binary.truncate(size)
    with path.open("a", encoding="utf-8") as stream:
        reference.shadow_log = stream
        try:
            if not reference.fresh_done:
                if stop():
                    save_progress(reference, stream)
                    return False
                reference._probe(0)
                reference.fresh_done = True
                save_progress(reference, stream)
            last_save = time.monotonic()
            for index, target in enumerate(reference.checks, 1):
                if target in completed:
                    continue
                while trainer.update_step < target:
                    if stop():
                        save_progress(reference, stream)
                        return False
                    shadow_step(reference, stream, fixed_actor_hash)
                    if time.monotonic() - last_save >= save_interval:
                        save_progress(reference, stream)
                        last_save = time.monotonic()
                if _reference_state(trainer) != fixed:
                    raise ValueError("offline training changed fixed Exp1 state")
                if index not in assays:
                    # Critic-only position: no assay input to bind, so no pending save.
                    if pending is not None:
                        raise ValueError("pending checkpoint at a critic-only position")
                    completed.append(target)
                    extra[COMPLETED] = list(completed)
                    save_progress(reference, stream)
                    last_save = time.monotonic()
                    print("CHECKPOINT_CRITIC_ONLY", index, target, output.name, flush=True)
                    continue
                if pending is None:
                    extra[PENDING] = pending = target
                    save_progress(reference, stream)
                elif pending != target:
                    raise ValueError("wrong pending checkpoint")
                # Never resave a pending assay's input before completion: branch
                # journal identity is bound to this exact durable checkpoint.
                state = latest_state_dir(root / "state")
                if state is None:
                    raise ValueError("missing pending checkpoint")
                checkpoint_dir = output / f"checkpoint-{index:02d}-u{target:08d}"
                if stop() or not evaluate_checkpoint(reference, state, checkpoint_dir,
                                                     source_commit, stop, wandb_entity,
                                                     protocol):
                    return False
                completed.append(target)
                extra[COMPLETED] = list(completed)
                extra.pop(PENDING)
                pending = None
                save_progress(reference, stream)
                last_save = time.monotonic()
                print("CHECKPOINT_COMPLETE", index, target, output.name, flush=True)
            if completed != list(reference.checks) or trainer.update_step != reference.update_budget:
                raise ValueError("incomplete longitudinal trajectory")
            return True
        finally:
            reference.shadow_log = None


def run_parent_row(row, output, binding, stop, wandb_entity):
    from .precision import set_matmul_precision
    from .replay_exp2_pilot import compose_replay_config
    from .replay_exp2_heldout import HeldoutReplayPilot
    from .replay_exp2_contract import admit_parent
    _, parent = admit_parent(row["manifest"], row["identity"])
    if parent != row["parent"]:
        raise ValueError("Exp1 parent manifest changed after admission")
    set_matmul_precision()
    if os.environ.get("EXP12_JAX_CACHE_ROOT"):
        from .precision import configure_compilation_cache
        configure_compilation_cache()
    reference = HeldoutReplayPilot(compose_replay_config(row["identity"]),
                                   str((output / "reference").resolve()),
                                   Path(row["manifest"]), row["identity"],
                                   checkpoint_count=CHECKPOINT_COUNT)
    try:
        if reference.parent != parent:
            raise ValueError("Exp1 parent binding changed")
        return run_longitudinal(reference, output, source_commit=binding["source_commit"],
                                stop=stop, wandb_entity=wandb_entity,
                                protocol=binding["protocol"])
    finally:
        reference.trainer.close()
