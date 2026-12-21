"""Fixed identities and branch conditions for Experiment 3 Pilot 2."""
from itertools import product

ENVIRONMENTS = (
    "dog-run", "humanoid-run", "myo-key-turn", "myo-pen-twirl",
    "hopper-hop", "myo-pose-hard",
)
REGIMES = ("small", "large")
PARENTS = tuple(product(ENVIRONMENTS, range(1, 4), REGIMES))
CHECKPOINT_UPDATES = 66_001
RAW_STEPS = 20_000
RETURN_MARKERS = (10_000, 15_000, RAW_STEPS)
FROZEN_GRADIENT_INTERVAL = 1_000
# Matched (C) pairs advance in interaction lockstep and stop when the first member
# reaches RAW_STEPS; the other member keeps its shorter raw count and reports its
# final return marker at pair end. Myo terminal sub-steps make raw counts differ.
MATCHED_PAIR_END = "interaction_lockstep_until_first_member_at_raw_horizon"

# Each entry names its W&B pilot, critic capacity, critic behavior, and update control.
BRANCHES = (
    *(("A", size, "learning", cap) for size, cap in product(REGIMES, (0.003, 0.01))),
    *(("B", size, mode, "stock") for size, mode in product(REGIMES, ("frozen", "learning"))),
    *(("C", size, mode, "matched") for size, mode in product(REGIMES, ("frozen", "learning"))),
)

# Legacy pool defaults. Device capacity is checked at pod startup.
NRP_JOB_COUNT = 8
NRP_WORKERS_PER_GPU = 2
NRP_MEMORY_PER_JOB = "64Gi"
