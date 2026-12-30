# Experiment 3 Pilot 4: what in the large critic's advice does the harm

Built, not submitted. No compute may start without the owner's approval for that job.
Design and decision rules: the frozen "exp3 cause pilot" design (section 8) in the private project
records. The rules are coded in `experiments/exp12/exp3_pilot4_gates.py`.

| Stage | Task per parent | Code |
|---|---|---|
| screen | untouched and random returns (Pilot 3's screen) | `exp3_pilot3_tests.screen` |
| a | generic share of each critic, 12 advice swaps | `exp3_pilot4_swap.py` |
| b | fresh critics S, S2, L, L2, 4x512 (D), 2x1536 (W) | `exp3_pilot4_refit.py` |
| c | L_gate, L_add, S_gate; needs b and a stage A decision that is not KILL | `exp3_pilot4_refit.py` |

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
All stages run on AMD EPYC Rome, because a parent's stages must share the screen's CPU model.
Memory (24 Gi, hand tasks 32 Gi) and the 3 h pod limit are unmeasured starting values. One Job
starts at most one pod more than it asks for; the 35 GPU-hour cap is not enforced across Jobs.

## Choices the design left open (fixed here, before any result)

- "Arms 1-4 reproduce Pilot 3": mean return within 5%, only on the same processor model.
- "Arm 11 loses less than 10%": mean over units of `1 - arm11/arm1`.
- Stage C "closes 50% or more ... in 10+ of 12": share of the summed gap, gate better than L in 10+ units.
- Held-out TD "at most 10% worse": median over parents of L_gate / L.
- A generic share of S at or below zero counts L's ratio as infinite when L's share is positive.
