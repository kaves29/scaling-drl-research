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
The CPU partition must have the **same CPU model** as the GPU nodes of wave 3, otherwise
Test B refuses to start (see "Arm 0 check" in the NRP section).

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

## NRP (Kubernetes) version

Status on 2026-12-25: **prepared, nothing submitted, nothing copied.** The four manifests
passed a server-side dry run. Same pool, tests, seeds, budgets and thresholds as on Delta;
only the way jobs start differs. `infra/nrp/exp3_pilot3.py` prints the Jobs.

### Waves

| Wave | Pods | GPU | CPU | Memory (limit) | Tasks at once x simulator processes | Pod time limit | Nodes |
|---|---|---|---|---|---|---|---|
| `copy` | 1 | - | 1 | 2 Gi | - | 2 h | CPU only |
| `screen` | 1 | - | 6 | 36 (40) Gi | 3 x 2 | 2 h | CPU only, AMD EPYC Rome |
| `a` | 3 | 1 | 8 | 40 (48) Gi | 3 x 3; below 20 GB of GPU memory 2 x 4 | 3 h | any listed GPU |
| `b` | 3 | 1 | 8 | 40 (48) Gi | same as `a` | 1.5 h | listed GPU **and** AMD EPYC Rome |

Kubernetes has no job dependencies, and NRP bans waiting with `sleep` in a Job. So each wave
is applied when the one before it is complete; `kubectl wait` on the own computer does that.
No pod waits with a GPU. A pod that finds nothing to do still spends a few minutes on its
set-up before it exits.

- The screen also builds the Python environment once and stores it beside the results. GPU
  pods unpack it, so set-up is shorter and all waves use the same packages.
- Every pod writes `logs/node_<pod>.txt` (node, GPU, driver, CPU, packages, image, commit) and
  `logs/gpu_<pod>.csv` (GPU use and memory every 5 s). Each result holds node, CPU and GPU model.
- A lost or evicted pod is replaced up to twice per place; its tasks are free at once after a
  normal stop and after 5 minutes otherwise.
- Each GPU wave may start 6 containers over all its Jobs (`logs/start_<pod>`), so waves `a`
  and `b` run at most 6 x 3 h + 6 x 3 h = 36 GPU-hours. Stage 1: about 12.3 were used when `b` was submitted, so at most 30.3.
  A pod that holds a GPU but never starts its container is not counted.
- GPU waves run in every US region: us-west has only one open listed GPU on EPYC Rome for `b`.

### GPU types

| Types | Evidence for JAX 0.4.34 | Memory |
|---|---|---|
| A10, L4, L40, L40S, RTX 3090, RTX 4090 | JAX listed the GPU in the logs of our running NRP pods | 23-46 GB, enough |
| TITAN RTX, V100 | Pilot 2 pods trained on them, by our notes and logs | 24 GB enough; 16 GB assumed enough for 2 tasks |
| A5000, RTX 4000 Ada, RTX 5000 Ada, Quadro RTX 6000, RTX 2080 Ti | Assumed: same GPU generation as a type above, driver 595 or newer | 20 GB and more enough; 2080 Ti (11 GB) assumed enough for 2 tasks |

JAX 0.4.34 brings its own CUDA 12 libraries. All nodes of these types report driver 580 or
newer. The V100 trouble of the application study came from its Warp build, which this pilot
does not use. On V100, 2080 Ti, TITAN RTX and Quadro RTX 6000 there is no TF32, so products run in FP32: slower,
and a precision difference **between** parents, never between the arms of one parent.

Left out: A100, H100, H200, GH200 (quota 0); A40, A6000, RTX 8000 (not offered as
`nvidia.com/gpu`); T4, A4000, Blackwell, V100 32 GB (every node reserved or closed); Pascal
cards (untested with these libraries, 12 GB or less, slow).

**GPU memory of one task**, from array sizes and the compiler's own figures (CPU build, not
measured on a GPU): about 2.6 GB while loading a large-reference parent; Test A up to about
3.5 GB if all critic work of 100 episodes is queued; Test B below 1 GB. The share of one task is 4.8 GB
or more on 16 GB and larger cards and 5.0 GB on the 2080 Ti.

### Arm 0 check: mixed CPU types can make it fail

The gate compares arm 0 of Test B with the screen: at most 5% apart in **every** parent. Both
are the same policy, seeds and noise, computed on the CPU. On one CPU model they are equal to
the last bit. Another model gets other machine code and rounds differently. Changing one
action by the smallest possible float step moved dog-run and humanoid-run to completely
different states within 50 to 200 decisions. The two means of 40 episodes are then almost
independent. With independent normal episode returns, the chance that at least one of 12
parents exceeds 5% is about:

| Spread of episode returns | 5% | 8% | 12% | 16% |
|---|---|---|---|---|
| Chance of a false INCONCLUSIVE | <0.1% | 6% | 54% | 88% |

Pilot 2 saw 3 to 16%, mostly 3 to 8%. The fix leaves the science alone:

1. `screen` and `b` run only on one CPU model, AMD EPYC Rome (family 23, model 49). It has the
   most open nodes: 60 without a GPU and 36 with a listed GPU, 30 of them A10 nodes with
   about 8 GPUs each.
2. Test B refuses to start on another CPU model than its screen.
3. Compiled code is kept per pod. In a shared folder, code compiled for one CPU could be
   loaded on another.

Test A has no such comparison between jobs, so it may use every CPU.

**Also fixed:** the parents were saved from a GPU, and the checkpoint library refuses to load
them where JAX has no GPU. The CPU-only screen would have failed on NRP and on a Delta CPU
partition alike.

### Commands

Each line needs the owner's approval. `$NS` is the namespace, `$SHA` the full approved commit.

```bash
cd main
job() { python infra/nrp/exp3_pilot3.py "$1" --sha $SHA --namespace $NS "${@:2}" | kubectl -n $NS apply -f -; }
ready() { kubectl -n $NS wait --for=condition=complete --timeout=${2:-24h} job/exp3-pilot3-$1; }

# 1. Copy. On Delta, then with a logged-in Globus CLI (staging folder: create it first,
#    writable for the Globus user; the first volume of the Globus pod is too full).
bash infra/nrp/copy_exp3_parents.sh list $EXP2 $LISTS
bash infra/nrp/copy_exp3_parents.sh send $EXP2 $LISTS $DELTA_COLLECTION $NRP_COLLECTION $STAGING
job copy && ready copy                # after the transfer succeeded; log: COPY_VERIFIED

# 2. Screens and timing trial. The trial's three tasks are normal results of the pool.
job screen && ready screen
job a --suffix trial --pods 1 --parents dog-run_seed3_reference_large \
    humanoid-run_seed3_reference_large dog-run_seed3_reference_small

# 3. After the trial was read and the numbers were settled:
job a && ready a && job b && ready b
```

`ready` keeps waiting when a Job fails: look at `kubectl get jobs` too. If the trial leads to
new slot numbers, they need a new commit, and the pool then starts a new results folder.

### What the timing trial must still measure

1. Mean GPU use (`gpu_<pod>.csv`), with and without set-up. NRP asks for more than 40%.
2. CPU use. NRP asks for 20 to 200% of the request, so at least 1.6 of 8 cores. Slow GPUs
   with humanoid-run tasks are the most likely to fall below.
3. Peak memory of the pod and of the GPU. Then: more tasks at once on 46 GB cards or not.
4. Time per task on the GPU type it got, set-up time, and reading speed of the volume.
5. If Test A doubles its starts, whether 2 hours per pod are enough on a slow GPU.
6. Test B is not timed by the trial, because the stage rule holds it back until all 12 Test A
   results are in. Watch the first `b` pod instead.

### Open risks

- No part of this has run on an NRP node. The dry run checks the form of the Jobs only.
- Equal rounding on all EPYC Rome nodes is expected, not tested. Check after wave `b` that arm 0
  equals the screen exactly (`largest_drift` 0); any other value means the CPUs still differ.
- Test B can use few GPU types besides the A10, so its queue may be longer.
- Different GPU types within the 12 parents are a recorded confound between parents.
- NRP allows at most 4 pods of one user below its use limits. Three GPU pods at a time stay under
  that only if other running jobs are not already below them.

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
- **NRP version.** Jobs, copy script and section above added. New in shared code: loading a
  GPU-saved parent without a GPU, CPU model and node in every result, Test B bound to the CPU
  model of the screen. Not submitted.
