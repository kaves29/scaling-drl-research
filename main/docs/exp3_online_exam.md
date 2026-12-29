# Exp3 online pilot: the equal-step exam

Pilot (development) work. Nothing here is submitted by building it, and each job needs the
owner's approval.

## Question

Is a larger critic's action gradient worse advice for the actor that trained with it, and
does that go with the return gap?

## Exam

The run's mean action `a0` is moved at every step by `e * sqrt(action_dim)` along a unit
direction, then clipped to [-1, 1]; `e` is the shift per action dimension, the same for
every critic.

| Arm | Direction |
|---|---|
| `base` | none |
| `critic_e` | gradient of the run's own critic at `a0` |
| `random_e` | random, drawn anew at each state |

`e` in 0.02, 0.05, 0.1. 40 episodes per arm, the same start states in every arm, no action
noise. Recorded per arm: return, discounted return, the gain the critic claims
(`sum gamma^t [Q(s,a) - Q(s,a0)]`), clipped share and the shift really applied.

Value error (separate episodes, stochastic policy): critic value against the simulator's
truncated soft return (tail weight below 1%), as MSE, bias and MSE / return variance.

Reading: `advice = critic - random` is the primary number. `humanoid-run` is the control
with no size gap. Stage rules (no thresholds are set in code):

- No small/large difference in `advice` on the gap tasks: drop the slope explanation.
- `critic` no better than `random` for both sizes: the exam cannot see a slope.
- Gap follows the return gap over training: still not a cause.

Known limits: Q is a soft Q and the exam policy has no noise, so `claimed` is approximate.
Clipping can shorten the critic shift more than the random one; the report warns.

## Cells

dog-run, dog-trot, myo-pen-twirl, humanoid-run; D2W512 and D4W1536; seeds 1-3: 24 tasks.

| Mode | What it does | Needs |
|---|---|---|
| `exam-exp1` | exam of the finished Exp1 runs (stage 1) | the runs' `run_metadata.json`, `DONE`, latest state (not the replay) |
| `train` | new runs with snapshots at 10, 20, 40, 60, 80, 100% | nothing |
| `exam-new` | exam of every snapshot (stage 2) | `train` finished |

New runs use the official Exp1 training settings with probes, fork and critic measurements
off, `run_role=dev`, W&B project `echocritic_exp3_online` (offline by default).

## Delta

From a clean checkout of the approved commit, with the usual site flags:

```bash
sbatch --array=0-23 main/infra/delta/exp3_online.sbatch "$REPO" "$PYTHON" "$RESULTS" "$SHA" exam-exp1 --runs "$SMALL_ROOT" "$LARGE_ROOT" "$LARGE_RECOVERY_ROOT"
```

```bash
sbatch --array=0-23 main/infra/delta/exp3_online.sbatch "$REPO" "$PYTHON" "$RESULTS" "$SHA" train
```

```bash
sbatch --array=0-23 main/infra/delta/exp3_online.sbatch "$REPO" "$PYTHON" "$RESULTS" "$SHA" exam-new
```

`--pack 2` with `--array=0-11` puts two tasks on one GPU. A training job that hits its time
limit saves and exits 75: submit the same array again until every run has `DONE`.

## NRP

```bash
python main/infra/nrp/exp3_online.py train --sha "$SHA" --namespace "$NS" > train.yaml
```

Then `exam-new`, or `exam-exp1 --runs <folders on the app volume>`. Results go to
`/data/exp3-online/results-<sha8>`. Exp1 runs that are only on Delta must be copied first;
this lists exactly the files needed:

```bash
python -m experiments.exp12.exp3_online_jobs files --runs "$SMALL_ROOT" "$LARGE_ROOT" > files.txt
```

## Read the results

```bash
python -m experiments.exp12.exp3_exam_report "$RESULTS/exams/exp1" --csv exam_exp1.csv
```

Check first: `load_ok` (the reloaded actor scores like its own saved evaluation).

## Not checked

No GPU run and no real Exp1 state: tested on CPU with tiny dog-run and myo-pen-twirl runs.
GPU time and memory are unmeasured. Start with one task (`--array=0`) before the whole array. Whether all 24 Exp1
states are still on disk is unknown; `files` reports the missing ones.
