# Experiment 3 Pilot 3: Delta submission plan and work log

Status on 2026-12-25: **draft. None of these pool jobs has been submitted.** The owner approves each
stage. Slots, workers, memory and time limits below are starting values; the one-parent
timing trial decides the final ones.

## In short

- Every job asks for one GPU and 16 cores and works on **one shared pool** of tasks in
  one results directory. A task is one test (`screen`, `a` or `b`) of one parent.
- Stage 1 is the 12 dog-run and humanoid-run parents: 36 tasks, 7 jobs. Stage 2 is the
  12 hand-task parents, with the same commit and the same results directory.
- A job that finds nothing free exits within seconds, before it loads JAX or a parent.
- Expected for stage 1: about 1.5 to 3.5 GPU-hours, 30 to 60 minutes after the first job
  starts. These are estimates, not measurements (see below).

## Why 1 + 3 + 3 jobs instead of 7 at the same moment

The approved rules have two waiting points: Test A starts after all 12 screens (seed
replacement is decided first), and Test B starts after the gate has read all 12 Test A
results. Seven jobs started together would offer 21 places for 12 tasks: three would exit
at once and the others would hold idle GPUs at both waiting points. Three waves linked by
Slurm dependencies hold no GPU while waiting.

| Wave | Jobs | Tests | Uses the GPU? |
|---|---|---|---|
| 1 | 1 | `screen` | No, simulators only |
| 2 | 3 | `a` | Yes |
| 3 | 3 | `b`, only if the gate releases it; otherwise they exit at once | Yes |

The screen never uses the GPU, so wave 1 is better sent to a **CPU partition**
(`--gpus-per-node=0` and the CPU partition and account). The launcher accepts that for
`--tests screen` only and refuses all other work without a GPU.

## Commands

Set these once. `SITE` holds the account and partition flags and stays out of this file.

```bash
REPO=...      # clean checkout of $SHA
PYTHON=...    # the project environment
EXP2=...      # directory with the finished Exp2 runs (read only)
RESULTS=...   # new, empty directory; the same one for both stages
SHA=...       # full approved commit of this branch
EXP2_SHA=...  # source_commit in the Exp2 manifests
SITE="..."
mkdir -p "$RESULTS/logs"
JOB="$REPO/main/infra/delta/exp3_pilot3.sbatch"
POOL="$REPO $PYTHON $EXP2 $RESULTS $SHA $EXP2_SHA"
send() { sbatch --parsable $SITE --output="$RESULTS/logs/slurm_%j.out" "$@" | cut -d';' -f1; }
```

Stage 1, 7 jobs:

```bash
S=$(send --time=00:30:00 $JOB $POOL --stage 1 --tests screen --slots screen=4:4)
A=$(for i in 1 2 3; do send --time=01:30:00 --dependency=afterany:$S \
      $JOB $POOL --stage 1 --tests a --slots a=3:5; done | paste -sd:)
for i in 1 2 3; do send --time=01:00:00 --dependency=afterany:$A \
      $JOB $POOL --stage 1 --tests b --slots b=3:5; done
```

Stage 2 uses the same commands with `--stage 2`. The pool refuses it unless the stage 1
result is CLEAR PASS or PARTLY THERE. After a clear pass a seed runs as soon as both of
its Exp2 runs are finished; after PARTLY THERE nothing starts until all 12 are finished.
The stage rule has no stop between Test A and Test B in stage 2, so there Test B follows
its own parent's Test A.

`--slots a=3:5` means: three Test A tasks fill one job, each with 5 simulator processes.
Mixed tasks share a job by their fractions (two `a=4` and one `b=2` fill one). Each
process may use at most 0.9 / slots of the GPU memory.

### Option for the owner, off by default

`--release-b-early` starts a parent's Test B right after its own Test A. Use it as one wave
after the screen: four jobs with `--tests a b --slots a=3:5 b=3:5 --release-b-early`. It
packs better, because Test B training is GPU work and Test A rollouts are CPU work. It
changes no result. The price: if the gate then says stop, the Test B work already done was
wasted. Once all 12 Test A results exist, the gate is obeyed in this mode too.

## Expected time and cost

**Counted:** per parent, Test A needs about 1.5e16 floating point operations on the GPU
and 2.4 million raw simulator steps; Test B about 1.0e16 and 0.8 million; the screen none
and 0.12 million. An unclear real gain doubles Test A once.

**Assumed:** the GPU sustains 40 to 80 TFLOP/s on these matrix products. One raw step
costs 0.41 to 2.2 ms (dog-run) and 0.15 to 0.6 ms (humanoid-run). The low ends are the
design document's figures, the high ends were measured on the development machine.

| Task | GPU seconds | Core-seconds / 16 | Highest possible GPU use |
|---|---|---|---|
| Test A, dog-run | 190-375 | 60-330 | 58-100% |
| Test A, humanoid-run | 190-375 | 20-90 | near 100% |
| Test B, either | 125-250 | 5-110 | near 100% |
| Screen | 0 | 1-17 | 0% |

The last column is GPU / max(GPU, cores): a ceiling from estimates, **not a prediction**.
Loading, hashing (several GB per task) and compiling lower it. No GPU use has been measured
yet. If the estimates hold, the GPU and not the CPU limits most of the work.

| | Expected GPU-hours | Most that the time limits allow |
|---|---|---|
| Stage 1 | 1.5-3.5 (about 5 if every Test A doubles) | 8 |
| Stage 2 | no more than stage 1 | 8 |

Both stages and the trial stay under the hard cap of 40 GPU-hours. If the trial projects
more than 40, stop and ask.

## Setting the numbers from the timing trial

1. `G` = mean GPU use in `logs/gpu_*.csv` during the task x its `run_seconds`.
2. `C` = `cpu_seconds_workers` + `cpu_seconds_main` in the result's `runtime`. Results of
   commit `6c5cf33` lack these fields: use workers x `run_seconds` of the screen, and 20
   times that for Test A.
3. The ceiling is `G / max(G, C / 16)`. More slots cannot beat it. They only hide loading,
   compiling and waiting.
4. Memory of one task is about `peak_mb_main` + workers x `peak_mb_worker`. Slots x memory must stay below `--mem`, and
   slots x GPU memory below 90% of the card. A dog-run task needs roughly 15 GB of RAM.
5. Take the most slots that fit both. For Test A prefer 5 workers: 25 episode groups split
   evenly over 5 processes, but only at 78% over 8.

## What to check

- Before: the trial finished, `git status` is clean, the Exp2 manifests all show
  `$EXP2_SHA`, and the 12 runs have `analysis.json`.
- During: `$PYTHON scripts/exp3_pilot3_pool.py --exp2-results $EXP2 --results $RESULTS
  --source-commit $SHA --exp2-commit $EXP2_SHA --stage 1 --status` from `$REPO/main` lists
  every task and starts nothing.
- After: mean GPU use per job:
  `awk -F', *' '{s+=$2} END {print s/NR "%"}' $RESULTS/logs/gpu_JOBID.csv`.
- Decision: `$PYTHON -m experiments.exp12.exp3_pilot3_gates --results $RESULTS/parents
  --stage 1` (or `final`). The last job also runs it. Stage 1 is never a GO.

## Resume and failures

- **Resume:** send the same command again. Finished tasks are skipped.
- **Killed job:** its tasks are free after 5 minutes without a sign of life, or at once if
  Slurm sent its warning first. A running or new job takes them; jobs do not wait for it.
- **Failed task:** the job reports it and does not try it again. Other jobs may, up to three
  attempts in total. Then the pool lists it as "given up". Read
  `logs/<parent>_<test>.<attempt>.log`, fix the cause and delete
  `claims/<parent>.<test>/`.
- **Bad node:** a job stops claiming after three failures.
- **Parent no better than random:** Test A stays closed. Send the jobs again with
  `--parents` and the full list, both references moved to the next seed.
- **Records:** `logs/pool_*.jsonl` (every start, end, failure and gate reading),
  `logs/gpu_*.csv`, one log per attempt, and commit, input hashes, settings, versions, times
  and memory inside each result.

## Work log

### 2026-12-25

- **Queue.** Took the claim idea from the application study's queue (exclusive create,
  refresh, takeover after 300 s). Not copied: file locks, and host names as owners, because
  two Slurm jobs can share a node and would take each other's tasks. A takeover creates the
  next numbered attempt instead of renaming the marker, so two jobs cannot both win.
- **Gate.** The pool runs the pilot's own gate command and releases Test B only on
  "Run Test B". Early release exists and is off.
- **Waves.** 1 + 3 + 3 jobs, for the reason given above.
- **Speed, no change of results.** Test A no longer waits for the critics between batches.
  Test B evaluates the 1,000-update actors while the GPU trains on to 2,000. Outputs before
  and after were identical to the last bit on CPU (Test A, Test B, 168 actor arrays), and a
  test compares the overlapped and the waiting order.
- **Looked at and left alone.** About half of a dog-run step is MuJoCo itself. Skipping the
  unused observation of the first of two repeated frames would mean editing shared
  environment code for a small gain.
- **Launcher.** Now starts the pool. Without a GPU it refuses everything but the screen, so
  the critics cannot fall back to the CPU unnoticed.
- **Tests.** Pool: 22, with several real processes on one results directory, takeover, empty
  pool, gate release both ways, failures, cancelling, both stages.
- **Full-size check.** The launcher, pool and real screen ran on a full-size dog-run/large
  state written by the Exp2 code (one core, no GPU): 286 s, 262 core-seconds in the
  simulators, 4.2 GB in the main process and 6.7 GB for 80 simulators. The state came from
  a few updates only, so its returns mean nothing.
- **Open.** Timing trial (commit `6c5cf33`, separate directory) not back. Its result cannot
  join the pool, because all results must come from one commit.
