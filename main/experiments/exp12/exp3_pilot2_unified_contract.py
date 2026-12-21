"""Frozen balanced population and checkpoint/axis contracts for Pilot 2."""
from itertools import product
from .exp3_pilot2_design import CHECKPOINT_UPDATES

PROTOCOL_V1 = "exp3-pilot2-unified-v1"
PROTOCOL_V2 = "exp3-pilot2-unified-v2-5assay"
# Default for new pools. V1 stays selectable and unchanged.
PROTOCOL = PROTOCOL_V2
ENVS = ("dog-run", "humanoid-run", "myo-key-turn", "myo-pen-twirl")
SEEDS = (1, 2)
REGIMES = ("small", "large")
PARENTS = tuple(product(ENVS, SEEDS, REGIMES))
# All 15 critic-training positions run under every protocol.
CHECKPOINT_COUNT = 15
# 1-based critic positions that run the 12-branch assay. Fixed before any
# v2 run: first, last, midpoint 8 and positions 8 +/- 4, i.e.
# 8 + round_half_away_from_zero(3.5 * k) for k = -2..2, symmetric about the
# midpoint of the critic trajectory (fractions 1/15, 4/15, 8/15, 12/15, 1).
ASSAY_POSITIONS = {
    PROTOCOL_V1: tuple(range(1, CHECKPOINT_COUNT + 1)),
    PROTOCOL_V2: (1, 4, 8, 12, 15),
}
UNIFIED_PROTOCOLS = tuple(ASSAY_POSITIONS)
JOB_COUNT = 10
WORKERS_PER_GPU = 2


def assay_positions(protocol):
    if protocol not in ASSAY_POSITIONS:
        raise ValueError("unknown unified Pilot 2 protocol")
    return ASSAY_POSITIONS[protocol]


def evaluation_step(reference, binding):
    step = reference.trainer.update_step
    if binding.get("protocol") not in UNIFIED_PROTOCOLS:
        if step != CHECKPOINT_UPDATES:
            raise ValueError("legacy Pilot 2 requires checkpoint 66001")
        return step
    index = binding.get("checkpoint_index")
    if (type(index) is not int or not 1 <= index <= CHECKPOINT_COUNT or
            index not in assay_positions(binding["protocol"]) or
            len(reference.checks) != CHECKPOINT_COUNT or
            reference.checks[index - 1] != step or
            binding.get("offline_critic_updates") != step or
            binding.get("critic_update_budget") != reference.update_budget or
            binding.get("normalized_progress") != step / reference.update_budget):
        raise ValueError("unified Pilot 2 checkpoint index, step or progress mismatch")
    return step


def validate_progress(checks, update, completed, pending):
    """A restart must never skip or replay an already committed checkpoint."""
    if len(checks) != CHECKPOINT_COUNT or sorted(set(checks)) != list(checks):
        raise ValueError("invalid schedule")
    if completed != list(checks[:len(completed)]):
        raise ValueError("checkpoint completions must be a contiguous prefix")
    if not 0 <= update <= checks[-1] or any(c > update for c in completed):
        raise ValueError("invalid training progress")
    remaining = checks[len(completed):]
    if remaining and update > remaining[0]:
        raise ValueError("training crossed an unfinished checkpoint")
    if pending is not None and (not remaining or pending != update or pending != remaining[0]):
        raise ValueError("pending checkpoint does not match the next scheduled update")
    return remaining[0] if remaining else None
