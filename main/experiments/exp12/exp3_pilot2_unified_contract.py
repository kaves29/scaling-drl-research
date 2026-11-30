"""Frozen balanced population and checkpoint/axis contracts for Pilot 2."""
from itertools import product
from .exp3_pilot2_design import CHECKPOINT_UPDATES

PROTOCOL = "exp3-pilot2-unified-v1"
ENVS = ("dog-run", "humanoid-run", "myo-key-turn", "myo-pen-twirl")
SEEDS = (1, 2)
REGIMES = ("small", "large")
PARENTS = tuple(product(ENVS, SEEDS, REGIMES))
CHECKPOINT_COUNT = 15
JOB_COUNT = 10
WORKERS_PER_GPU = 2


def evaluation_step(reference, binding):
    step = reference.trainer.update_step
    if binding.get("protocol") != PROTOCOL:
        if step != CHECKPOINT_UPDATES:
            raise ValueError("legacy Pilot 2 requires checkpoint 66001")
        return step
    index = binding.get("checkpoint_index")
    if (type(index) is not int or not 1 <= index <= CHECKPOINT_COUNT or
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
