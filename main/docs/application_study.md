# Application study: how to run it

A Leo Rover drives to a goal without losing its radio link. The actor is small and sees little; the critic may see the
true state during training. The question is which critic (size and information) teaches the actor best.

The code is separate from the core experiments. It lives in `application/`, `configs/app/`, `scripts/app/` and
`tests/test_app_*.py`. It uses the core networks and the core SAC update without changing them.

**Every cluster submission needs the owner's approval.**

## What gets trained

| Study | Runs | What changes |
|---|---|---|
| Experiment 1 | 450 | 3 critic sizes x 3 critic inputs x 10 seeds x 5 environments |
| Oracle (part of Experiment 1) | 150 | actor and critic see the true state and the sensors; 3 sizes x 10 seeds x 5 environments |
| Pilot 1, knowledge ledger | 0 new | reads finished Experiment 1 runs, seeds 1-3 |
| Pilot 2, aliasing sweep | 120 | 4 or 1 RSSI readings instead of 10 |
| Pilot 3, critic swap | 180 short | fresh critic for an actor taken at 50% of its training |

Critic inputs: `symmetric` (what the actor sees), `privileged_obs` (true state plus goal direction, odometry and range
scan), `privileged_history_obs` (the same plus the actor's RSSI history). The oracle (`oracle_obs`) gives the actor and
the critic all of it. Every setting is in `configs/app/base.yaml`, with a comment on where the value comes from.
"start" means: a first value that the owner may change.

### Critic inputs changed on 29 December 2026

The build plan gave the privileged critic and the oracle the true state only, so they had to work out the goal
direction and the walls from coordinates and map crops. They now read the sensors too. Runs named `_privileged`,
`_privileged_history` and `_oracle` used the old inputs: do not mix them with the `_obs` runs. The symmetric critic's
inputs did not change, so its finished runs stay valid.

Run `input_check` first (12 runs). If it closes the gap, run `exp1_obs`, `oracle_obs` and `pilot2_obs`; they skip
every finished run. Each job needs the owner's approval.

```bash
python scripts/app/nrp/render.py input_check --sha SHA --pvc NAME --products MODELS --entity ENTITY
```

### Two small jobs

| Kind | Runs | What |
|---|---|---|
| `exp1_symmetric` | 50 listed | symmetric D4W1536 only; finished runs are skipped, saved ones resume, nothing else is trained |
| `map_check` | 6 | trial input `privileged_obs_nomaps`: `privileged_obs` without the two 16 x 16 maps; D2W512, mazes and warehouse, seeds 1-3 |

```bash
python scripts/app/nrp/render.py exp1_symmetric --sha SHA --pvc NAME --products NVIDIA-GeForce-RTX-4090 --entity ENTITY \
  --critic-workers D4W1536=1
python scripts/app/nrp/render.py map_check --sha SHA --pvc NAME --products NVIDIA-A10 --entity ENTITY
```

The official analysis and Pilot 1 leave `privileged_obs_nomaps` out. Compare it with the `input_check` runs.

## Set up

Two Python 3.12 environments. The simulator needs glibc 2.34 or newer and an NVIDIA driver 580.178.04 or newer.
Run everything from `main/`.

```bash
uv venv --python 3.12 /abs/envs/app
uv pip install --python /abs/envs/app/bin/python --index-strategy unsafe-best-match -r requirements-app.txt
uv venv --python 3.12 /abs/envs/radio
uv pip install --python /abs/envs/radio/bin/python -r requirements-app-radio.txt
export PYTHON=/abs/envs/app/bin/python RADIO_PYTHON=/abs/envs/radio/bin/python
```

The core JAX pins (`jax 0.4.34`, `flax 0.8.4`, `optax 0.2.3`) are unchanged. Isaac Lab needs newer versions of NumPy,
Gymnasium, Hydra and OmegaConf than the core environment, so the two studies cannot share one environment.

To copy the code to a cluster without the repository, make one archive. It holds every folder the scripts need and the commit:

```bash
bash scripts/app/bundle.sh /abs/app_study.tar.gz      # then there: tar xzf app_study.tar.gz && cd app_study
```

A single script copied alone does not work. A run needs no internet, except for W&B.

## Run it, in this order

**1. Preflight.** On one node of every GPU type, before anything else (about 2 minutes after the first compile):

```bash
bash scripts/app/preflight.sh
```

It must end with `[preflight] OK`. It fails on a driver older than 580.178.04. What we know so far: Delta A100-SXM4-40GB has
driver 595.112.13; NRP A10 and L4 pods have 620.70.10. On NRP 175 GPUs have 580.x (preflight.sh rejects a 580 older than 580.178.04) and 81 have no label, so the job
template must keep its driver rule. Delta's other GPU partitions were not checked.

**2. Layouts and radio maps.** Once. Every run must use the same files (each run records their hashes).

```bash
$PYTHON scripts/app/build_assets.py --part layouts --env all --overrides assets_root=/abs/assets
$RADIO_PYTHON scripts/app/build_assets.py --part radio --env all --overrides assets_root=/abs/assets
```

Layouts take about 1 minute. Radio maps take about 2 to 4 seconds per layout on one CPU core (250 layouts x 5 environments).

**3. Smoke test.** The whole chain with toy settings and W&B offline:

```bash
bash scripts/app/smoke.sh /abs/empty/dir
```

**4. Benchmark.** Finds how many seeds fit in one process, per critic size. One command per line of the table:

```bash
for critic in D2W512 D4W1024 D4W1536; do for k in 1 2 5 10; do
  $PYTHON scripts/app/benchmark.py --critic $critic --seeds $k --overrides assets_root=/abs/assets
done; done | tee /abs/benchmark.jsonl
```

**Packing (owner):** one seed per process, and 7 (D2W512), 5 (D4W1024) or 3 (D4W1536) processes per GPU
(`scripts/app/nrp/packing.sh`). `manifest.py run --critic-workers ...` runs one critic size at a time. The NRP benchmark job
starts exactly this many processes together and fails if one runs out of memory. A run then costs `gpu_hours_per_run / W`.
**Check the budget here:** the 900 runs cost about 756 full runs. At 4,000 GPU hours one full run may cost at most 5.3 hours.
A run that runs out of GPU memory stops its worker (never the pod's last one) and is taken again later, so a smaller
GPU ends up with as many processes as fit. The 7/5/3 numbers are not benchmarked.

With one seed per process, the held-out validation TD error of a run is missing (NaN) at a check if no other seed of the
same condition has reached that check. This mostly affects the first runs of each condition.

**5. Reward sweep** (development seeds). It compares outage cost 0.1 / 0.3 / 1.0 and collision cost 2 / 5 / 10.

```bash
$PYTHON scripts/app/manifest.py build --study reward_sweep --out /abs/jobs/reward_sweep.jsonl \
  --overrides assets_root=/abs/assets --overrides results_root=/abs/results
$PYTHON scripts/app/manifest.py run --jobs /abs/jobs/reward_sweep.jsonl --workers 1
$PYTHON -m application.analysis --results-root /abs/results --out /abs/analysis
```

`development.csv` has success, connected success, outage time and collisions for each pair. Returns of different pairs
cannot be compared, because the reward itself changes. The owner picks the pair; write it into `configs/app/base.yaml`.

**6. Run-length check.** The same three commands with `--study length_check` (20 runs of 1M transitions). If the curves in
`development_length_check.png` still rise after 500k, tell the owner before Experiment 1. Change `num_env_steps` only then.

**7. Experiment 1 and the oracle.**

```bash
for study in exp1_obs oracle_obs; do
  $PYTHON scripts/app/manifest.py build --study $study --out /abs/jobs/$study.jsonl \
    --overrides assets_root=/abs/assets --overrides results_root=/abs/results
done
```

`build` stops if the study does not have exactly its number of runs. Then submit.

- **NRP:** `scripts/app/nrp/render.py` writes the jobs, in this order: `assets` (CPU), `bench` (1 GPU: preflight, then the
  planned processes per GPU), then `exp1` (studies `exp1_obs` and `oracle_obs`, 10 pods x 1 GPU), `pilot2`, and `pilots13` after
  Experiment 1 seeds 1-3 are done. Every pod clones the given commit, installs the environment and runs one shared queue
  on the volume. Each pod needs `--products` with as much GPU memory as the benchmark GPU or more. Give the volume 2.5 TB
  (all studies need about 2.2 TB). `render.py` needs `--sha --pvc --entity`, and W&B reads the secret `echocritic-wandb`.
- **Delta:** `scripts/app/delta_job.sbatch`. The same queue, but every array task gets its own part of the list.

What the queue does, in `<results>/<project>/_claims/`: a `.lock` file per run (no two processes can train one run), a `.log`
with the output, and `.failures.jsonl`. A job that fails 3 times in a pod is left to the next pod. `status` lists what is missing.

**8. Pilots.** `pilot2` can start at any time. `pilot1` and `pilot3` need finished Experiment 1 runs: `pilot3` the symmetric
D2W512 and D4W1536 runs, `pilot1` those two sizes with all four inputs, both for seeds 1-3. Use the same `build` and `run`.

**9. Check and analyse.**

```bash
$PYTHON scripts/app/manifest.py status --jobs /abs/jobs/exp1_obs.jsonl --verbose
$PYTHON -m application.analysis --results-root /abs/results --out /abs/analysis
```

## Videos on Kaggle (T4)

`scripts/app/record.py` films the rover in the simulator. Ready notebook (cells 1 and 2, then plays the videos):
[open in Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/kaves29/scaling-drl-research/blob/application-study/main/scripts/app/kaggle_videos.ipynb).
Turn Internet on and use a T4. By hand, cell 1, install:

```
!git clone -q -b application-study https://github.com/kaves29/scaling-drl-research /kaggle/working/repo
!pip install -q uv && uv venv -q --python 3.12 /tmp/env
!cd /kaggle/working/repo/main && uv pip install -q --python /tmp/env/bin/python --index-strategy unsafe-best-match -r requirements-app.txt
```

Cell 2, the five environments with random driving (no trained policy needed):

```
%cd /kaggle/working/repo/main
!XLA_PYTHON_CLIENT_PREALLOCATE=false /tmp/env/bin/python scripts/app/record.py --out /kaggle/working/videos
```

Cell 3, a saved policy. Upload as a Kaggle dataset: one run folder (`run_metadata.json` and `snapshots/step_*.npz`;
`replay.npz` is not needed) and the assets folder of its environment (`assets/app_<env>/`). A run saves its policy at
50% and 100% of training; the newest one is filmed.

```
!XLA_PYTHON_CLIENT_PREALLOCATE=false /tmp/env/bin/python scripts/app/record.py --out /kaggle/working/videos \
    --run "/kaggle/input/<dataset>/<run folder>" --assets /kaggle/input/<dataset>/assets --episodes 5
```

Videos appear in `/kaggle/working/videos` (Output tab). They play at twice real time.

## If something stops

- Start the same command again. Finished runs are skipped; an interrupted one goes on from its last save (every 100k
  transitions). The learner continues exactly; GPU physics can differ in the last digits, so a resumed run is not bit-exact.
- Do not build a study again with another seed grouping while its jobs run. Runs are safe, but a half-finished group must
  start from the beginning in another group.
- A run is complete only when its directory has a `DONE` file.

## What each run saves

`<results_root>/<W&B project>/<run name>/`: `run_metadata.json` (config, commit, versions, map hashes), `metrics.jsonl`
(everything that goes to W&B), `eval/` (every step of every evaluation episode), `checks/` (raw arrays of the 5 checks),
`snapshots/` (weights at 50% and 100%, and the whole replay). 
**Disk space per full run: 0.5 GB with D2W512, 2.4 GB with D4W1024, 5.1 GB with D4W1536.** Experiment 1 with the oracle needs about
1.6 TB, all studies about 2.2 TB. Most of it is the critic's optimiser state in the two snapshots, which no pilot reads.

| Keys | Meaning |
|---|---|
| `train/*` | the core study's metrics, same names |
| `eval/*`, `eval_train/*` | fixed episodes on held-out / training layouts, deterministic policy |
| `eval_scrambled/*` | held-out episodes where the RSSI history is replaced by random ones (at 50% and 100%) |
| `eval/connected_success_5s` | reached the goal with at most 5 s of outage (also 0, 1, 2, 10 s) |
| `eval/goal_dead/*`, `eval/goal_live/*` | the goal is inside / outside a dead zone |
| `rollout/*` | the same numbers for the training episodes |
| `probe/*` | plasticity probe at 20, 40, 60, 80, 100% |
| `probe_r2/<network>/<layer>/<value>` | how well a linear read-out finds a hidden value, on unseen layouts of the replay |
| `heldout/*`, `supplementary/*` | TD error on own replay (D), another seed's replay (V) and fresh data (H); value error against Monte Carlo returns |
| `teaching/*` | change of Q when one input is scrambled; size of dQ/da; bias of Q |
| `data/*` | what the replay contains |

"Outage" uses the noisy reading, as the reward does. The `true_...` keys use the signal without noise. V is the
replay of another seed of the same condition at the same point: the next seed in the process or, with one seed per process,
the nearest earlier seed whose files exist (`supplementary/validation_seed` says which). With one seed per process the first
seed of every condition finds none, so its V keys are empty (NaN).

## Speed: what was done, and what needs a decision

Measured on NRP: GPU hours per finished run on current code (run time divided by the runs that shared the GPU,
counted from overlapping W&B times):

| GPU | D2W512 | D4W1024 | D4W1536 |
|---|---|---|---|
| RTX 4090 | 0.6 (3 processes, older code) | not run on current code | 5.1 (1 process) |
| A10 | 1.3 (7 processes) | 5.7 (2 processes) | 11.9 (1 process) |
| L4 | 1.8 (3 processes, older code) | 8.6 (2 processes) | 16.7 (1 process) |

- The GPU is the limit: 93 to 100% busy in every run sampled, also with one D4W1536 process. A second large process
  halves the speed of both, so packing large critics saves nothing. D2W512 gains a little.
- **The 5 and 3 processes of `packing.sh` do not fit 24 GB:** one D4W1536 process holds about 10 GB, one D4W1024 about 5.5 GB.
  The queue then drops workers, and a run that stops at its first check loses up to 100k transitions. On 24 GB cards
  give `--critic-workers "D2W512=7 D4W1024=2 D4W1536=1"` to `render.py`.
- Submit a commit that contains `90ba9fd` (kernel gradient layout): D4W1536 went from 15.6 to 11.9 hours on A10 and
  from 8.5 to 5.1 on RTX 4090.
- Evaluations and checks take 3 to 8% of a run.
- Nearly all failed attempts of Experiment 1 ran out of GPU memory: the teaching check (fixed in `8d55d04`), and too many
  processes on one pod, which the queue of that time did not reduce (fixed in `02928c1`).

Measured on one CPU core (no GPU was available), before and after:

| Part | Before | After |
|---|---|---|
| Simulator, one control step, 16 rovers | 29.2 ms | 17.6 ms |
| Control step with toy networks, 250 layouts (simulator + learner) | 75 ms | 50 ms |
| Control steps for all evaluations and checks of one run (upper limit) | 37,600 | 10,600 |
| One evaluation (toy length) | 12.1 s | 5.6 s |
| First update step, empty / warm compile cache, 250 layouts | 39 s / 14 s | 14 s / 7 s |
| Compile cache on disk (one environment) | 310 MB | 3.6 MB, shared by all environments |
| Memory of the process, 250 layouts | 5.2 GB | 2.1 GB |

How: the 10 physics steps are one captured call; the reset code runs only when an episode ended; 50 rovers per seed drive
the evaluation episodes at once; the maps are not compiled into the programs; snapshots are written in the background; the
ground plane is a local file. Motion is identical to before (compared number by number over 160 steps with collisions).

These would be faster but change the study, so they were **not** done: acting with the policy from one step earlier (simulator
and learner could then overlap), fewer evaluations or shorter checks, more training rovers, leaving the critic's optimiser
state out of the snapshots (half the snapshot size).

## Choices the owner should check

The reward costs, the sensor noise and these start values were not fixed by the plan:

- **Decisions.** One decision every 0.2 s (action repeat 2 of a 0.1 s control step, as in the core study). An episode is
  500 decisions (100 s), gamma 0.99, and a run of 500k decisions is 1M control steps.
- **Simulation.** Physics step 0.01 s. Wheel friction acts through an elliptic friction cone with `impratio` 10; with the
  default the rover could hardly turn. A step of 0.02 s was up to 17% off in turning, 0.01 s within 8% of 0.0025 s.
- **Rover.** Built from the URDF's numbers (about 5.5 kg; the vendor states about 7 kg), with boxes for the body. The URDF
  limits wheels to 6.0 rad/s, but 0.4 m/s needs 6.4. We do not limit the wheel speed. Motor gain 0.5 and inertia 0.01 are guesses.
- **Radio.** A 3 m concrete ceiling, antennas at 1.0 m and 0.25 m, signal averaged over 0.5 m x 0.5 m. Transmit power is set per
  environment so that 25% of the area is dead on average. It comes out low (-10 to -24 dBm), as a stand-in for longer links.
  Of 8 possible base stations per layout, the 4 that best fit the 10-40% range are kept.
- **Sensors.** Scan at 0.2 m height; critic map crops of 4 m x 4 m.
- **Evaluation.** 50 held-out layouts x 1 fixed episode, the same for every run. 50 rovers per seed drive them at the same
  time; only 16 rovers train.
- **Pilot 3.** It evaluates every 10k transitions. The branch critics start from the seed's own initial weights.

## Borrowed code

| Source | Licence | Used for |
|---|---|---|
| Isaac Lab 3.1.0, Newton 1.9.0, MuJoCo-Warp 4.1.0, Warp 1.20.1 | BSD-3 / Apache-2.0 | installed packages: simulator |
| Sionna RT 2.2.1 | Apache-2.0 | installed package: radio maps |
| rliable 1.2.0 | Apache-2.0 | installed package: statistics |
| LeoRover/leo_common-ros2 `e4975e1` | MIT | robot numbers (masses, sizes); no files copied |
| UWRobotLearning/WheeledLab `a5017ce` | BSD-3 | the idea of one friction value per episode; no code copied |
| FLAIROx/JaxMARL `3f4f3d3` | Apache-2.0 | ideas for layout generators; no code copied |
| PureJaxRL, Flashbax | Apache-2.0 | the pattern of a compiled loop with replay on the GPU; no code copied |
| this repository, `origin/exp2-official` | - | formulas of held-out TD error and Monte Carlo value error |

## Video of a trained policy

`python scripts/app/nrp/render.py video --run RUN_FOLDER --sha SHA --pvc PVC --entity ENTITY --products NVIDIA-L4`
writes a 20 s MP4 to `/data/app-study/videos`: the arena, a follow camera, the actor's drive command and the
critic's score. The episodes are held-out ones in their fixed order, none picked by result.
