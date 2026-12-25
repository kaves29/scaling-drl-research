# Experiment 3 Pilot 2 design

## Goal

Compare three ways to investigate why a larger critic may produce worse actor outcomes. This is a direction-finding pilot based on the held-out Experiment 2 setup.

## Parents and workload

The intended grid is six environments, three seeds, and two Experiment 1 critic regimes.

| Environment | Seeds | Regimes |
|---|---|---|
| dog-run | 1–3 | small, large |
| humanoid-run | 1–3 | small, large |
| myo-key-turn | 1–3 | small, large |
| myo-pen-twirl | 1–3 | small, large |
| hopper-hop | 1–3 | small, large |
| myo-pose-hard | 1–3 | small, large |

That is 36 intended parent identities. A parent must be a restorable held-out Experiment 2 checkpoint at exactly 66,001 critic updates. The inventory recorded 20 candidates, and restoration was not yet verified. Inventory and restore parents before scheduling. Run only verified parents, report missing identities, and never substitute a different checkpoint silently.

Each usable parent has 12 planned branches with 20,000 raw environment steps each. The maximum is 432 branches and 8.64 million raw steps. Record outcome markers at 10,000, 15,000, and 20,000 steps. Do not add separate actor evaluation episodes. Use each branch's on-policy episode returns.

## Branch setup

Every branch starts from an independent copy of its parent actor and matching saved critic. Branches have their own optimizer, replay, random state, and environment state. Learning critics train on experience collected by their own branch. A frozen critic keeps its parameters fixed while the actor learns. Branches do not share mutable state.

### Pilot A — update size

For each critic size, run a learning critic with stock actor updates and KL caps 0.003 and 0.01. This is six conditions per parent. The stock condition can also serve Pilot B if its state and logging match exactly.

For each capped update, make one optimizer proposal and scale only its parameter change to meet the target KL. Do not change optimizer moments while testing scales. Use common calibration observations to measure old-to-candidate KL. Use at most 12 bisection refinements. Accept when achieved KL is within max(1e-7, 5% of target). If KL is invalid or matching fails, skip the update, preserve optimizer state, and log the reason. Record proposed and applied KL, scale, and skipped updates.

### Pilot B — critic learning and gradient differences

For each critic size, compare frozen and learning critics under stock actor updates. This gives four conditions per parent.

Every 1,000 raw steps, compare the saved small and large critics' actor gradients on the same fixed diagnostic observations and actions. Record cosine similarity, norms, normalized difference, and agreement summaries. In learning branches, also record their own critic's gradient diagnostics on the same calibration data. These are observations only. Do not replace one branch's gradient with another branch's gradient.

### Pilot C — matched actor change

For each critic size and critic mode (frozen or learning), compare stock updates with updates whose realized KL is matched across the small and large conditions. This gives four conditions per parent.

Match KL throughout training, not only on the first update. For each paired update, use common calibration observations and set the target to the smaller proposed KL. Scale only the larger proposal down. Use the same 12-refinement and tolerance rule as Pilot A. If either update is zero or invalid, skip both and preserve both optimizer states. Record proposals, target, accepted KL, scale, and skip reason.

Amendment 2026-12-21 (`MATCHED_PAIR_END`): the two members advance in interaction and update lockstep, and the pair ends when its first member reaches the raw-step horizon. Myo tasks can terminate after the first repeated simulator step, so a member can end a few raw steps short; it records its final return marker on a `pair_end` row, which aggregation counts at the horizon. Dog-run and humanoid-run members always reach the horizon together.

The branch constants currently define 12 conditions total because stock conditions are reused across pilots. The runner must verify reuse is state- and log-equivalent. Otherwise, execute separate branches and report the expanded count.

## W&B and files

Log to three projects: Experiment-3-Pilot-2A, Experiment-3-Pilot-2B, and Experiment-3-Pilot-2C. Use one stable run ID per parent and branch so restarts resume the same record. Log parent identity, checkpoint and data hashes, branch, critic size and mode, update rule, seed, source commit, environment, and step budget.

Keep append-safe raw per-step records and parent-level outputs. Report each pilot and critic size separately. Summaries include parent coverage, missing parents, returns at each marker, existing held-out actor outcomes, and the relevant KL or gradient measures. Keep the small and large records distinct. Derive any combined comparison from the retained parent-level data.

Checkpoint enough state to resume without repeating finished work. Validate source, parent, held-out data, branch configuration, random state, environment, replay, optimizer, and counters before resuming. Reject mismatched state.

## NRP plan

The initial target is eight separate Kubernetes Jobs, each with one L40, 64 GiB host RAM, and two concurrent parent workers. Jobs draw from one durable shared task pool. Claims must be atomic and recoverable. A finished worker immediately claims the next available task. Jobs exit when all work is claimed and complete, or when the wall-time safety margin requires a checkpoint and clean exit.

Two workers per L40 is an estimate from Delta memory snapshots, not a measured L40 result. Qualify two workers with the actual Pilot 2 workload on one L40 and record peak GPU memory, host memory, runtime, and worker replacement before production queueing. The Kaggle attempt failed during DNS setup and supplied no memory measurement.

## Launch checks

1. Inventory parents and verify restoration, exact update count, identities, source/config, payload and held-out data hashes, and required model and optimizer state.
2. Run a short end-to-end check of frozen and learning modes, stock and capped/matched updates, logging, saving, and resume.
3. Measure two workers on one L40 and confirm memory headroom and worker replacement.
4. Verify W&B project access and stable resume behavior.
5. Generate and inspect all eight Job manifests. Queue production Jobs only after these checks pass.

On a failed check, stop before production submission and preserve diagnostic output.
