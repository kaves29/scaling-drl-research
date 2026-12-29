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

## Where the Exp1 runs are (Delta, read by the local agent on 29 December 2026)

All 24 cells are on Delta. `--runs` takes these three folders:

- dog-run, humanoid-run, myo-pen-twirl (18 cells, source `f597ee9`, project
  `echocritic_method_c_ten_96`):
  `/projects/biqc/skaveti1/exp96/campaign_owner_f597ee9_20261019T230748Z/campaign/checkpoints/exp1`
- dog-trot D2W512:
  `/work/hdd/biqc/skaveti1/echocritic_official_exp1_small_retry1_20261105_22e1666`
- dog-trot D4W1536:
  `/work/hdd/biqc/skaveti1/echocritic_official_exp1_large_nofork_20261105_d12ae8b`

A tiny run made with the `f597ee9` code loads and matches its saved evaluation on CPU.
NRP refused new jobs that day for low account utilization.

## Delta

From a clean checkout of the approved commit, with the usual site flags:

```bash
sbatch --array=0-23 main/infra/delta/exp3_online.sbatch "$REPO" "$PYTHON" "$RESULTS" "$SHA" exam-exp1 --runs "$EXP96_EXP1_ROOT" "$SMALL_ROOT" "$LARGE_ROOT"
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

## Rehearsed on CPU (29 December 2026)

- Delta script, all three modes, real D2W512 and actor sizes, short training budget, with a
  stand-in `nvidia-smi` and a hand-labelled copy of that run as the "Exp1" parent.
- NRP pod commands for `exam-exp1`: real clone and checkout of the pushed commit, then the same
  script, with stand-ins for `apt-get`, the virtual environment and the GPU check.
- D4W1536 (dog-run, short training) saved, reloaded and examined.
- The GPU package set resolves for Linux x86_64 and Python 3.12.

## First test on a cluster (needs the owner's approval)

One task: Delta `--array=0` with `exam-exp1` (dog-run D2W512 seed 1). It passes if the job exits
0, the result has `matches_saved_eval: true`, and the log shows no CPU fallback warning. Note the
run time and peak GPU memory before submitting the other 23. On NRP, set `completions` and
`parallelism` to 1 in the rendered YAML.

## Not checked

No GPU run, no real Exp1 state, no cluster scheduling, volumes, package install or EGL.
GPU time and memory are unmeasured. W&B shows a finished Exp1 run for all 24
cells (read 29 December 2026); dog-run seed 1 (both sizes) is listed twice with identical final
returns. Whether the states are still on disk is unknown; `files` reports the missing ones.
