# Experiment 3 Pilot 4: what in the large critic's advice does the harm

No compute may start without the owner's approval for that job.
Design and decision rules: the frozen "exp3 cause pilot" design (section 8) in the private project
records. The rules are coded in `experiments/exp12/exp3_pilot4_gates.py`.

| Stage | Task per parent | Code |
|---|---|---|
| screen | untouched and random returns (Pilot 3's screen) | `exp3_pilot3_tests.screen` |
| a | generic share of each critic, 12 advice swaps | `exp3_pilot4_swap.py` |
| b | fresh critics S, S2, L, L2, 4x512 (D), 2x1536 (W) | `exp3_pilot4_refit.py` |
| c | L_gate, L_add, S_gate; needs b and a stage A decision of PASS or MIXED | `exp3_pilot4_refit.py` |

One job runs tasks of a shared results folder (new, empty, outside Pilot 3's):

```bash
EXP3_POOL=scripts/exp3_pilot4_pool.py sbatch [site flags] --export=ALL infra/delta/exp3_pilot3.sbatch \
  REPO PYTHON EXP2_RESULTS RESULTS SOURCE_SHA 954b51e4cd58634e3f1b68535f73760e0818501c \
  --tests screen a --parents PARENT...
```

Read a decision after all 24 parents of its stage:

```bash
python -m experiments.exp12.exp3_pilot4_gates --results RESULTS/parents --stage a --pilot3-results PILOT3_RESULTS/parents
```

Run order: one dog-run parent for timing; screen and a on all 24; check the stage A decision;
b on dog-run and humanoid-run, stop if L does not show the gap; b on the hand tasks; c.

Each parent needs the last state of its Exp2 run and `official/raw_01000000/{heldout.npz,metrics.json}`.
On NRP, `infra/nrp/exp3_pilot4.py` prints the Jobs (it applies nothing). The parents must be in
one folder of the app volume; a pod stops before any work if one of their files is missing.

```bash
# GPU stages: RUN_SHA is the commit of the results folder they continue (the screen's commit).
python infra/nrp/exp3_pilot4.py --tests b --parents PARENT... --pods N --sha RUN_SHA --namespace NS
python infra/nrp/exp3_pilot4.py --tests c --parents PARENT... --pods N --sha RUN_SHA --namespace NS
# Decisions and the exploratory readout: newer code may read older results.
python infra/nrp/exp3_pilot4.py --gate a --sha NEW_SHA --results-sha RUN_SHA --namespace NS \
  --pilot3-results PILOT3_RESULTS/parents [--explore]
```

A Job name counts its pod starts: give a repeated Job a new `--suffix`. Stage c stops before any work
unless stage A says PASS or MIXED. After UNUSABLE only the owner can release it, with `--c-on-unusable-a`;
nothing overrides KILL.

All stages run on AMD EPYC Rome, because a parent's stages must share the screen's CPU model.
Memory (24 Gi, hand tasks 32 Gi) and the 3 h pod limit are unmeasured starting values. One Job
starts at most one pod more than it asks for; the 35 GPU-hour cap is not enforced across Jobs.

## Twin-critic trace (exploratory, added after stage B)

`exp3_pilot4_trace.py` reuses one parent's saved stage B critics (no refit). It trains the S, S2, L
and L2 actor copies again, and at 0, 100, 200, 500 and 1000 updates records each copy's real return and
the Q gain of its actions over the parent's, as judged by all four critics. One GPU task per parent, on
the same processor model as the screen. It decides nothing and writes outside the results folder:

```bash
python -m experiments.exp12.exp3_pilot4_trace --run-dir EXP2_RUN --exp2-commit 954b51e4cd58634e3f1b68535f73760e0818501c \
    --results PILOT4_RESULTS/parents --out NEW_FOLDER
```

Planned parents: `myo-key-turn_seed3_reference_large` and `humanoid-run_seed4_reference_large` (control).
`drift_from_stage_b` near 0 shows the copies match stage B's.

## Choices the design left open (fixed here, before any result)

- "Arms 1-4 reproduce Pilot 3": mean return within 5%, only on the same processor model.
- "Arm 11 loses less than 10%": mean over units of `1 - arm11/arm1`.
- Stage C "closes 50% or more ... in 10+ of 12": share of the summed gap, gate better than L in 10+ units.
- Held-out TD "at most 10% worse": median over parents of L_gate / L.
- A generic share of S at or below zero counts L's ratio as infinite when L's share is positive.

## Exploratory readout (added after stage A had run)

`exp3_pilot4_explore.py` prints no decision and replaces no frozen rule. It scores every actor as
(return - random) / (parent - random), both from the parent's screen, and reads any subset of parents:
per environment, locomotion, hand tasks, all. The frozen gates still need all 24 parents.

With `--pilot3-results` it compares arms 1-4 with Pilot 3 episode by episode. What differs between
the pilots in the code: the compiled actor-update program (12 arms and 3 critics, not 5 and 2) and, per
pod, the GPU model. Turing cards (TITAN RTX, Quadro RTX 6000, RTX 2080 Ti) have no TF32, so they
multiply in FP32 and the others in TF32. Same in both: batches, keys, start seeds, noise, learning rule,
evaluation shapes and package pins. Rounding as the cause is supported if arm 0 is identical episode by episode,
arms 1-4 are not, and their drift stays within about 2 standard errors. A drift beyond that is a
fault or a real TF32/FP32 effect; repeat one parent on the GPU model Pilot 3 used to tell them apart.

## What a code change forces

| Change | Rerun |
|---|---|
| gates, exploratory readout, NRP launcher, docs | nothing |
| `exp3_pilot4_{run,swap,refit}.py`, Pilot 3 modules they import, `scale_rl`, the pool | a pod on the new commit gets a new results folder: screen, a and b again before c |

The application branch computes the critics' kernel gradient without a transpose (commit `90ba9fd`).
There it cut the run time of D4W1536 by 24% (A10) to 40% (RTX 4090). This branch does not have it, because
it would change the run commit; take it over only when the pilot is started afresh.
