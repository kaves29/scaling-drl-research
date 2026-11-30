"""Prepare a new Pilot 2 parent using the unchanged held-out Exp2 update path.

Keep the initial fresh probe, fixed Exp1 actor/replay, shadow initialization,
sampling and held-out collection. Stop at the first exact checkpoint BEFORE
Exp2 diagnostic branches. Save and verify a new, truthfully source-bound parent.
"""
import hashlib
import json
import os
from pathlib import Path
import time
from contextlib import contextmanager

from experiments.exp12.exp3_pilot2_design import CHECKPOINT_UPDATES


@contextmanager
def preparation_logging():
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


def advance_to_parent(reference, stop, *, save_interval=120):
    """Use the source replay update loop and never call the Exp2 assay."""
    import flax.serialization
    from experiments.exp12.online_exp2_pilot import _reference_state
    from experiments.exp12.state import latest_state_dir

    trainer = reference.trainer
    if not reference.checks or reference.checks[0] != CHECKPOINT_UPDATES:
        raise ValueError(f"Expected first checkpoint {CHECKPOINT_UPDATES}, got {reference.checks}")
    latest = latest_state_dir(reference.root / "state")
    if latest is None:
        trainer._attach_logger()
    else:
        reference.restore(latest)
    if not 0 <= trainer.update_step <= CHECKPOINT_UPDATES:
        raise ValueError("Wave 2 prep cannot resume past its target")
    if trainer.extra_state.get("online_exp2_pending_checkpoint"):
        raise ValueError("Refusing a parent with pending Exp2 diagnostic work")
    fixed = _reference_state(trainer)
    if not reference.fresh_done:
        reference._probe(0)
        reference.fresh_done = True
        reference.save()
    fixed_actor_hash = hashlib.sha256(
        flax.serialization.to_bytes(trainer._sac_agent.actor.params)
    ).hexdigest()
    last_save = time.monotonic()
    # Each attempt gets an independent log, so a crash cannot silently append
    # duplicate update rows to an apparently continuous history.
    log = reference.root / f"shadow-updates-attempt-{time.time_ns()}.jsonl"
    with log.open("x") as stream:
        reference.shadow_log = stream
        try:
            while trainer.update_step < CHECKPOINT_UPDATES:
                if stop():
                    stream.flush()
                    reference.save()
                    return None
                reference._check_resource_cap()
                batch, indices = trainer.buffer.sample(return_indices=True)
                reference._shadow_updates(
                    trainer, {k: v[None] for k, v in batch.items()}, indices[None],
                    None, compiled=True, fixed_actor_hash=fixed_actor_hash,
                    log_stream=stream,
                )
                trainer.update_step += 1
                if trainer.update_step % 1000 == 0:
                    stream.flush()
                    if time.monotonic() - last_save >= save_interval:
                        reference.save()
                        last_save = time.monotonic()
            if _reference_state(trainer) != fixed:
                raise ValueError("Wave 2 offline prep modified the fixed reference")
            # Do not rewrite a completed checkpoint on each branch retry.
            if latest is None or trainer.update_step != CHECKPOINT_UPDATES or not (
                latest / "online_exp2_manifest.json"
            ).is_file() or json.loads(
                (latest / "online_exp2_manifest.json").read_text()
            ).get("offline_critic_updates") != CHECKPOINT_UPDATES:
                stream.flush()
                reference.save()
            return latest_state_dir(reference.root / "state")
        finally:
            reference.shadow_log = None


def open_reference(row, root):
    from experiments.exp12.precision import set_matmul_precision
    from experiments.exp12.replay_exp2_heldout import HeldoutReplayPilot
    from experiments.exp12.replay_exp2_pilot import compose_replay_config
    from experiments.exp12.replay_exp2_contract import admit_parent

    _, parent = admit_parent(row["manifest"], row["identity"])
    if parent != row["parent"]:
        raise ValueError("Exp1 parent changed after Wave 2 planning")
    cfg = compose_replay_config(row["identity"])
    # Extend only the population allow-list. No optimizer, model, replay or
    # numerical settings are overridden; the original parent parity check runs.
    env = row["identity"]["environment"]
    if env not in cfg.online_exp2.environments:
        cfg.online_exp2.environments = list(cfg.online_exp2.environments) + [env]
    set_matmul_precision()
    reference = HeldoutReplayPilot(cfg, str(root.resolve()), Path(row["manifest"]),
                                   row["identity"], checkpoint_count=15)
    if reference.parent != parent:
        reference.trainer.close()
        raise ValueError("Restored Exp1 identity mismatch")
    return reference


def prepare_and_run(row, output, binding, stop, wandb_entity):
    from experiments.exp12.exp3_pilot2_parent import verified_parent_payload
    from experiments.exp12.exp3_pilot2_runner import run_parent
    from infra.nrp.exp3_pilot2_pool import checkpoint_digest, write_record

    root = output / "prepared-parent"
    with preparation_logging():
        ref = open_reference(row, root)
        try:
            if ref.source_commit != binding["source_commit"]:
                raise ValueError("Wave 2 preparation source mismatch")
            checkpoint = advance_to_parent(ref, stop)
        finally:
            ref.trainer.close()
    if checkpoint is None or stop():
        return False
    # Reconstruct and restore the serialized checkpoint before running branches.
    with preparation_logging():
        ref = open_reference(row, root)
        try:
            ref.restore(checkpoint)
            payload = verified_parent_payload(checkpoint, ref.heldout_path, ref,
                                              binding["source_commit"])
            if ref.trainer.update_step != CHECKPOINT_UPDATES or set(ref.shadows) != {"small", "large"}:
                raise ValueError("Incomplete prepared parent")
            receipt = dict(type="RESTORE_OK", run=row["run"], parent=ref.parent,
                           source_commit=binding["source_commit"],
                           parent_source_commit=binding["source_commit"],
                           updates=CHECKPOINT_UPDATES,
                           config_sha256=ref.config_hash, source_sha256=ref.source_hash,
                           checkpoint_sha256=checkpoint_digest(checkpoint),
                           heldout_sha256=ref.heldout_sha,
                           payload_sha256=hashlib.sha256(payload).hexdigest(),
                           wave2_plan_sha256=binding["plan_sha256"])
            marker = output / "PREPARED.json"
            if marker.exists():
                if json.loads(marker.read_text()) != receipt:
                    raise ValueError("Prepared parent receipt changed")
            else:
                write_record(marker, receipt)
        except BaseException:
            ref.trainer.close()
            raise
    try:
        return run_parent(ref, receipt, output / "branches",
                          wandb_entity=wandb_entity, checkpoint_requested=stop)
    finally:
        ref.trainer.close()
