# Application study: how to run it

A Leo Rover drives to a goal without losing its radio link. The actor is small and sees little; the critic may see the
true state during training. The question is which critic (size and information) teaches the actor best.

The code is separate from the core experiments. It lives in `application/`, `configs/app/`, `scripts/app/` and
`tests/test_app_*.py`. It uses the core networks and the core SAC update without changing them.

**Status: built and tested on CPU only. No GPU job has run. Every cluster submission needs the owner's approval.**

## What gets trained

| Study | Runs | What changes |
|---|---|---|
| Experiment 1 | 450 | 3 critic sizes x 3 critic inputs x 10 seeds x 5 environments |
| Oracle (part of Experiment 1) | 150 | actor and critic both see the true state; 3 sizes x 10 seeds x 5 environments |
| Pilot 1, knowledge ledger | 0 new | reads finished Experiment 1 runs, seeds 1-3 |
| Pilot 2, aliasing sweep | 120 | 4 or 1 RSSI readings instead of 10 |
| Pilot 3, critic swap | 180 short | fresh critic for an actor taken at 50% of its training |

Critic inputs: `symmetric` (what the actor sees), `privileged` (true state only), `privileged_history` (true state plus the
actor's RSSI history). Every setting is in `configs/app/base.yaml`, with a comment on where the value comes from.
"start" means: a first value that the owner may change.

## Set up

Two Python 3.12 environments. The simulator needs glibc 2.34 or newer and an NVIDIA driver 595.58.03 or newer.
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

## Run it, in this order

**1. Preflight.** On one node of every GPU type, before anything else (about 2 minutes after the first compile):

```bash
bash scripts/app/preflight.sh
```

It must end with `[preflight] OK`. It fails on a driver older than 595.58.03. What we know so far: Delta A100-SXM4-40GB has
driver 595.112.13; NRP A10 and L4 pods have 620.70.10. On NRP 175 GPUs still have 580.x and 81 have no label, so the job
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

Take the `k` with the lowest `gpu_hours_per_run` that fits in memory, and write it into `seeds_per_process` in
`configs/app/studies.yaml`. **Check the budget here:** the 900 runs cost about 756 full runs. At 4,000 GPU hours one full run
may cost at most 5.3 hours.

**5. Reward sweep** (development seeds). It compares outage cost 0.1 / 0.3 / 1.0 and collision cost 2 / 5 / 10.

```bash
$PYTHON scripts/app/manifest.py build --study reward_sweep --out /abs/jobs/reward_sweep.jsonl \
  --overrides assets_root=/abs/assets --overrides results_root=/abs/results
$PYTHON scripts/app/manifest.py run --jobs /abs/jobs/reward_sweep.jsonl --shard 0/1
$PYTHON -m application.analysis --results-root /abs/results --out /abs/analysis
```

`development.csv` has success, connected success, outage time and collisions for each pair. Returns of different pairs
cannot be compared, because the reward itself changes. The owner picks the pair; write it into `configs/app/base.yaml`.

**6. Run-length check.** The same three commands with `--study length_check` (20 runs of 1M transitions). If the curves in
`development_length_check.png` still rise after 500k, tell the owner before Experiment 1. Change `num_env_steps` only then.

**7. Experiment 1 and the oracle.**

```bash
for study in exp1 oracle; do
  $PYTHON scripts/app/manifest.py build --study $study --out /abs/jobs/$study.jsonl \
    --overrides assets_root=/abs/assets --overrides results_root=/abs/results
done
```

`build` stops if the study does not have exactly its number of runs. Then submit, one GPU per shard:
Delta: `scripts/app/delta_job.sbatch`. NRP: `scripts/app/nrp_job.yaml` (fill in the `<...>` fields first).

**8. Pilots.** `pilot2` can start at any time. `pilot1` and `pilot3` need finished Experiment 1 runs: `pilot3` the symmetric
D2W512 and D4W1536 runs, `pilot1` those two sizes with all four inputs, both for seeds 1-3. Use the same `build` and `run`.

**9. Check and analyse.**

```bash
$PYTHON scripts/app/manifest.py status --jobs /abs/jobs/exp1.jsonl --verbose
$PYTHON -m application.analysis --results-root /abs/results --out /abs/analysis
```

## If something stops

- Start the same shard again. Finished runs are skipped; an interrupted one goes on from its last save (every 100k
  transitions). The learner continues exactly; GPU physics can differ in the last digits, so a resumed run is not bit-exact.
- Do not build a study again with another seed grouping while its jobs run. Two processes could train the same seed.
- A run is complete only when its directory has a `DONE` file.

## What each run saves

`<results_root>/<W&B project>/<run name>/`: `run_metadata.json` (config, commit, versions, map hashes), `metrics.jsonl`
(everything that goes to W&B), `eval/` (every step of every evaluation episode), `checks/` (raw arrays of the 5 checks),
`snapshots/` (weights at 50% and 100%, and the whole replay). **A full run needs about 0.25 GB; plan about 0.25 TB.**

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

"Outage" uses the noisy reading, as the reward does. The `true_...` keys use the signal without noise. V needs a second
seed in the same process; with `seeds_per_process: 1` those keys are empty.

## Choices the owner should check

The reward costs, the sensor noise and these start values were not fixed by the plan:

- **Simulation.** Physics step 0.01 s. Wheel friction acts through an elliptic friction cone with `impratio` 10; with the
  default the rover could hardly turn. A step of 0.02 s was up to 17% off in turning, 0.01 s within 8% of 0.0025 s.
- **Rover.** Built from the URDF's numbers (about 5.5 kg; the vendor states about 7 kg), with boxes for the body. The URDF
  limits wheels to 6.0 rad/s, but 0.4 m/s needs 6.4. We do not limit the wheel speed. Motor gain 0.5 and inertia 0.01 are guesses.
- **Radio.** A 3 m concrete ceiling, antennas at 1.0 m and 0.25 m, signal averaged over 0.5 m x 0.5 m. Transmit power is set per
  environment so that 25% of the area is dead on average. It comes out low (-10 to -24 dBm), as a stand-in for longer links.
  Of 8 possible base stations per layout, the 4 that best fit the 10-40% range are kept.
- **Sensors.** Scan at 0.2 m height; critic map crops of 4 m x 4 m.
- **Evaluation.** 50 held-out layouts x 1 fixed episode, the same for every run.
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
