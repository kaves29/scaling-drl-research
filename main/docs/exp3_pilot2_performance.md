# Pilot 2 CPU profiling and GPU qualification

The local candidate descends from dff6d89b1a658c16940e5b624fbd09029176c3c1.
The 15-hour target and GPU equivalence are unverified. No production launch
or change to the parent population, actor rules or worker contract is implied.

## Measurement scope

See [CPU receipts](exp3_pilot2_profile.json). For each environment, the
profile covers two checkpoints with twelve branches each, eight raw steps
per branch, one offline critic update per checkpoint, seed 1, batch four,
replay minimum one, synthetic training and held-out data and width-eight
networks. It uses real simulator steps. Initial probing and W&B are disabled.
The checkpoint averages include compilation and exclude reference construction.
The tiny synthetic runs use two lengths (6, 16, 16), mock environments, and
no shadow JSONL, so only the real-simulator fixtures support the shadow log
comparison. All timings are CPU wall seconds with JAX 0.4.34, NumPy 1.26.4.

| Environment | Baseline s/checkpoint | KL only | Plus temperature | Final | Ratio |
|---|---:|---:|---:|---:|---:|
| humanoid-run | 8.703 | 3.035 | 2.490 | 2.318 | 3.75 |
| dog-run | 9.337 | 3.591 | 3.059 | 2.974 | 3.14 |
| myo-key-turn | 8.981 | 3.136 | 2.512 | 2.359 | 3.81 |
| myo-pen-twirl | 8.415 | 2.898 | 2.401 | 2.338 | 3.60 |

These are successive measurements, not independent estimates of each effect.
The final assay is too short for intermediate snapshots. Do not attribute
its timing difference from the preceding trial to the new cadence.

The pinned profiler accidentally printed its last timer label in the environment
field. The four stored environment labels follow the original iteration order
and were checked against distinct matching candidate digests. The original
timers for hashing and journal restore included post-run verification. The final
profiler separates this readback as verify_seconds. Compare the total elapsed
and inner-loop timings, not tiny changes in these two counters. Journal restore
in a fresh run only checks for existing state. A complete GPU parent restore
and remote publication were not timed. The SHA-256 values cover sorted branch
records, normalized critic records (only source_sha256 excluded), and the
shadow training state. Full-size networks and GPU parity require a separate test.

From main/ in each checkout, using the candidate's absolute script path and
the current checkout first on PYTHONPATH, use the same installed dependencies.

    export JAX_PLATFORMS=cpu WANDB_MODE=offline MUJOCO_GL=disable
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTHONPATH="$PWD" python "$PROFILE" humanoid-run dog-run myo-key-turn myo-pen-twirl

## Engineering decisions

The original actor KL code repeatedly constructs Flax and TFP objects. Cache
a shape-specific schedule of individual JAX operations. Weights, replay,
observations, entropy, keys and optimizer state remain dynamic. Preserve the
highest-precision KL context. A fused KL altered outputs at two of four
tested shapes. Fused temperature changed Adam state at the third update.
The replacement preserves operation boundaries and uses JAX 0.4.34 Jaxpr
interfaces. Requalify on version or backend changes. It still dispatches
many small kernels. CPU results cannot bound GPU launch overhead.

The full unified runner now writes intermediate snapshots every 1,000
interactions instead of 100. It still records every interaction and optimizer
tick and flushes on a stop request and at completion. Abrupt interruption
can lose up to 999 interactions since the last successful intermediate write.
A local 32 MiB state proxy with 1,000 rows took median 0.247 s versus 0.0243 s
over three trials per cadence. Restoring took about 0.015–0.016 s. This
isolates journal I/O, not PVC performance. The two-checkpoint integration test
compares a per-step save control with a restarted default-cadence candidate.

TF32 remains as configured. No cross-branch batching, parallel branch mutation,
larger optimizer batches, asynchronous publication or sampling changes were
accepted. Branch-local replay, process-global RNG swaps, matched decisions
and mutable environment state need independent parity tests for those changes.
Updating the CPU request does not provide a measured speed improvement.

## Approved-allocation procedure for the owner

The [strategic merge patch](../infra/nrp/exp3_pilot2_l40.patch.yaml) targets
the pilot container in an unsubmitted unified Job template. Retain one L40,
two workers and 64 GiB RAM. Trial four CPUs rather than eight given the
reported 2.2 cores combined. Check host use, disk, VRAM and GPU activity.
Do not use the production pool for comparisons. The selector and runtime
guard remain L40-only. Other GPU types require owner review and separate
qualification. Check current NRP usage rules before any launch.

After separate authorization, use an isolated allocation and two clean
checkouts with the original writer history. Keep the candidate spot script
path external to the pinned checkout. From each checkout's main/ directory,
set SPOT to the absolute candidate script path, use the same admitted manifest
and SHA, and supply distinct new output paths. Use the same GPU model and
software. No production claims or W&B publications are made.

    python "$SPOT" "$MANIFEST" "$SHA" dog-run large "$BASE_OUT"
    python "$SPOT" "$MANIFEST" "$SHA" dog-run large "$NEW_OUT" --compare "$BASE_OUT/receipt.json"

The first invocation requires the pinned baseline. The second checks the held-out
digest, ten group record streams covering twelve branches, shadow records and
training fingerprint. Both stop after the first checkpoint. Report any mismatch
as a failed qualification. A single comparison does not measure two-worker
throughput, all environments or a 15-checkpoint run. Never resume older
production state under the new commit without separate identity validation.

## Round 2 CPU qualification, 2026-12-21

[Raw two-checkpoint receipts](exp3_pilot2_round2.json) use base = ff0823e5,
A = 4caaa6e7, B = ddcfc6d9 with PILOT2_SHARED_PREFIX=1. A2 and B2 add
the distribution cache in 75e81eeb, off/on for prefix reuse respectively.
WA and WB exercise the same final paths with --warmup (32 raw steps,
14 transitions before learning, additional policy timer). Each trial ran
in a fresh CPU process, sequential environments in table order. Use the
profiler from the corresponding revision. The extended fixture changes
branch replay minimum only after reference setup. Final CLI also reports
held-out file SHA. The original short fixture receipts lack that field.
No GPU, publication, live restore or production training measurement.
One pair of checkpoints per cell includes compilation. Small differences
and the separate distribution cache benefit are unresolved.

Measured seconds per shortened checkpoint. Cells show base / A2 / B2.
Exclusive host timers include waits inside the timed call. Update excludes
KL and temperature. Assay residual includes simulator construction,
calibration and Python control. Restore checks fresh journals only.

| Phase | humanoid-run | dog-run | myo-key-turn | myo-pen-twirl |
|---|---:|---:|---:|---:|
| update | 0.778 / 0.821 / 0.843 | 0.803 / 0.807 / 0.797 | 0.762 / 0.819 / 0.839 | 0.856 / 0.822 / 0.852 |
| assay | 0.327 / 0.331 / 0.343 | 0.959 / 0.929 / 0.944 | 0.320 / 0.344 / 0.356 | 0.339 / 0.308 / 0.321 |
| KL | 0.689 / 0.507 / 0.532 | 0.649 / 0.535 / 0.528 | 0.603 / 0.531 / 0.550 | 0.606 / 0.558 / 0.561 |
| critic | 0.198 / 0.201 / 0.196 | 0.169 / 0.171 / 0.171 | 0.225 / 0.217 / 0.213 | 0.229 / 0.162 / 0.188 |
| evaluation | 0.153 / 0.166 / 0.155 | 0.146 / 0.146 / 0.148 | 0.149 / 0.161 / 0.216 | 0.156 / 0.152 / 0.155 |
| temperature | 0.153 / 0.110 / 0.114 | 0.114 / 0.113 / 0.114 | 0.114 / 0.130 / 0.122 | 0.120 / 0.119 / 0.121 |
| collection | 0.049 / 0.049 / 0.049 | 0.051 / 0.054 / 0.051 | 0.051 / 0.055 / 0.052 | 0.053 / 0.050 / 0.055 |
| env | 0.016 / 0.015 / 0.016 | 0.041 / 0.040 / 0.039 | 0.052 / 0.054 / 0.056 | 0.036 / 0.035 / 0.035 |
| parent_save | 0.058 / 0.055 / 0.054 | 0.055 / 0.054 / 0.054 | 0.054 / 0.052 / 0.056 | 0.059 / 0.054 / 0.055 |
| journal | 0.009 / 0.009 / 0.009 | 0.013 / 0.010 / 0.010 | 0.009 / 0.009 / 0.010 | 0.010 / 0.009 / 0.009 |
| hash | 0.003 / 0.003 / 0.003 | 0.003 / 0.003 / 0.003 | 0.003 / 0.003 / 0.004 | 0.004 / 0.003 / 0.003 |
| restore | 0.000003 / 0.000003 / 0.000003 | 0.000003 / 0.000003 / 0.000003 | 0.000003 / 0.000003 / 0.000003 | 0.000003 / 0.000003 / 0.000003 |
| seconds | 2.451 / 2.285 / 2.331 | 3.021 / 2.880 / 2.877 | 2.365 / 2.398 / 2.497 | 2.507 / 2.297 / 2.381 |

### Measurement coverage and repeated inputs

| Output | Computation and reuse boundary | Tier B effect |
|---|---|---|
| Held-out digest and gradient batch | Verify archive and parent, sample observations with checkpoint-derived key. Same file across checkpoints, different keys and learned weights. | Unchanged. Never reuse earlier checkpoint evaluations. |
| Critic records and training fingerprints | Frozen reference, replay stream, paired shadow updates, target and optimizer state, RNG. Each training step consumes new state. | Unchanged. No branch feeds the parent. |
| Branch transitions, returns, markers and replay | Same initial policy, seed, statistics and key across ten groups. Step each simulator independently and keep its own replay and RNG. | Only fresh pre-update sampling is shared. Observation bytes must agree at every step. Restored branches sample independently. |
| Actor, temperature and learning critic metrics | Branch batch, actor key, critic, entropy, optimizer state and accepted actor. Initial proposals can coincide within size. Subsequent state depends on all prior decisions. | No update removed. No sharing after the first tick. |
| Proposed, target and applied KL, skips and paired matching | Fixed calibration per assay, verified for each group. Reuse proposal delta across fractions and old distribution only on exact actor and batch identity. Existing fraction memoization avoids repeats. | Both matched members still decide jointly. No reduced budget. |
| Gradient comparisons | Saved pair shares actor, critics, temperature, batch and diagnostic key throughout a checkpoint. Compute once per CDQ setting. Learning critic varies. | All scheduled measurements retained. |
| Longitudinal contrasts, seed differences, histories | Same checkpoint IDs, raw records, shared stock baselines, regime strata and seed pairs. | No new independent samples. Scalar publication was disabled locally. |

A2 and B2 matched base for branch digest, normalized critic digest and
shadow training fingerprint in all four environments. WA and WB also
matched each other including held-out SHA. Same scientific call counts.
The shared prefix removes 308 policy calls per two extended checkpoints
in each simulator. Policy time saved was 24, 24, 31 and 24 ms in table order.
This relies on the pinned SAC sampler updating only its JAX key and the
wrapper updating observation statistics. The switch retains the post-call
key and action while applying each branch's own statistics update. Recheck
this invariant on sampler changes. No change in paired sampling units or
outcomes was observed. Leave off pending GPU qualification.

Do not truncate bisection at first tolerance. For KL = 0.0117 times scale
squared and cap 0.003, one refinement accepts 0.5 versus 2074/4096 after
twelve. This changes the actor. See test_first_in_tolerance_is_not_the_final_kl.
Keep stock early exit. Cross-branch batched GEMMs can change rounding and
matched decisions. Do not share post-update trajectories, fuse KL or Adam,
or reuse checkpoint gradients across training steps.

### Conditional wall-time scenarios

Estimated hours per checkpoint / 15 checkpoints. Multiply owner round-one
scenarios (1.2–1.3 h humanoid and 3.3 h dog) by the corresponding short
CPU time ratio. Myo has no GPU anchor. For illustration only, scale the
humanoid midpoint (1.25 h) by Myo candidate CPU time divided by humanoid
base CPU time. Using dog instead gives roughly 38–41 h per Myo parent.
These are sensitivity scenarios, without statistical intervals or accounting
for startup, queues, preemptions, GPU contention or publication.

| Environment | A2 | A2 plus shared prefix |
|---|---:|---:|
| humanoid-run | 1.12–1.21 / 16.8–18.2 | 1.14–1.24 / 17.1–18.5 |
| dog-run | 3.15 / 47.2 | 3.14 / 47.1 |
| myo-key-turn | 1.22 / 18.3 | 1.27 / 19.1 |
| myo-pen-twirl | 1.17 / 17.6 | 1.21 / 18.2 |

Dog needs about 68% less time under that transfer assumption. Even
eliminating all measured A2 KL time leaves 2.345 s of 2.880 s. The two
largest residuals are assay overhead and branch updates. Setup has
disproportionate weight at eight raw steps. First use existing timestamped
journals to separate sustained group throughput from initialization. If
needed, separately authorize one real checkpoint comparison before spending
on more workers. Ten independent groups permit scheduling across CPU
processes with separate RNG and journals, but GPU contention, memory and
publication ordering require qualification. Even ideal four-way parallelism
needs over 90% parallel work for a 3.15x gain.

For the spot commands above add --round1 to both calls for ff0823e5.
Run the candidate again with a fresh output and --shared-prefix against the
same control. Repeat per environment and regime. The script forces the
default off unless explicitly requested and records the mode in the receipt.

## Round 3, 2026-12-21

**Do not qualify these historical humanoid assays as successful controlled learning.**
[Timing and parity receipts](exp3_pilot2_round3.json) include aggregate counts and
timestamps, with no training records. No new cluster jobs. The historical
production source in a sampled journal is dff6d89b. Its actor and controls
file hashes matched the local files. The original pods were gone. The shared
NRP volume was readable at
`/data-west/echocritic-transfer/exp2-next-20261129/exp3-pilot2-unified/pool`.
No pod stdout or profiler trace was recovered.

### Production wall time

Measured minutes, averaged over seed 1, both regimes, checkpoints 1 and 2,
December 7–11. Each assay had ten groups and each group had 100 JSONL
segments. File modification times proxy flushes. They include filesystem
delay, other tenants and pauses. The table uses consecutive differences of
segment times 1, 49, 50 and 100 within a group. The remainder between groups
includes setup, publication and the next group's first segment.

| Interval | Humanoid | Dog |
|---|---:|---:|
| Replay fill before first update segment | 51.5 | 71.0 |
| Transition to first update | 1.2 | 1.7 |
| Capped A after segment 50 | 82.4 | 313.7 |
| Stock B after segment 50 | 60.0 | 68.2 |
| Matched C after segment 50 | 68.6 | 201.1 |
| Between groups | 2.7 | 21.8 |
| First to last segment | 266.3 | 677.4 |

Before the first segment, held-out archive to first flush took 24.8–25.2 min
for humanoid and 25.6–27.2 min for dog. Between checkpoints 1 and 2 the
gaps were 17.7–18.2 and 22.1–24.8 min respectively. Both include critic
training. Initial setup alone is unidentifiable. Parent metadata was rewritten
on dog, so it cannot time process start. Myo key's corresponding initial
archive gap was 16.5–17.8 min. Its eight completed A groups had a median
75.3 min after segment 50. No complete Myo checkpoint or pen directory
was available in the sampled pool.

A and C explain 88.5% of the difference by interval, without isolating
hardware effects. Among seed 1 small checkpoint 1 segments 60, 80 and 95
by mtime, 1,924/2,400 dog A records and 1,200/2,400 dog C records applied
non-unit scales, with no invalid KL. Humanoid skipped all 4,800 controlled
records. A second sample at segment 75 covering both seeds, both regimes
and checkpoints 1–2 has 12,800/12,800 invalid humanoid A/C records.
Logged proposed KL ranged from 0.00824 to 0.18858 in A and 0.00169 to
0.09209 in C. Positive proposals suggest later validation failures.
The journals do not record failed trial values. Preserve the original policy
until a separate scientific decision. The spot script now records the failed
fraction and first invalid scalar per fraction. An invalid result can match
a baseline digest. Check both.

### Environment and phase measurements

Run `python -m infra.nrp.exp3_pilot2_physics` on CPU. Seed 1 random controls,
100 warmup then 2,000 timed interactions, mean contacts at interaction end.
Episode lengths include completed warmup episodes, with early endings and
wrapper behavior. All use 20,000 raw steps per branch, repeat 2, replay
minimum 5,000 and two updates per eligible interaction. Observation width
is the actor input. Critic width is observation plus action. Isolated costs
use ten copies of the final state, each advanced for 100 raw-equivalent
steps with fixed controls. These states differ from the wrapped benchmark.
Only final qpos, qvel and act bytes were compared, all equal.

| Task | Obs/action/critic | nv/substeps | Contacts | Episode mean / configured limit | Wrapped µs/raw | Isolated µs/raw serial / four threads |
|---|---|---|---:|---|---:|---|
| Humanoid | 67/21/88 | 27/5 | 2.11 | 1001.5 / 1000 | 149 | 85 / 27 |
| Dog | 223/38/261 | 79/3 | 3.84 | 1001.5 / 1000 | 411 | 533 / 168 |
| Key | 93/39/132 | 24/10 | 14.46 | 93.6 / 100 | 626 | 419 / 132 |
| Pen | 83/39/122 | 29/5 | 4.38 | 23.3 / 100 | 325 | 184 / 58 |

Measured exclusive host seconds per short checkpoint, warm persistent cache,
round 2 / round 3. Other includes environment, sampling, save and journal.
Two checkpoints each. Compilation can occur even with cache hits.

| Phase | Humanoid | Dog | Key | Pen |
|---|---:|---:|---:|---:|
| Assay residual | .339/.329 | .919/.904 | .317/.292 | .299/.295 |
| Branch updates | .485/.494 | .435/.431 | .455/.441 | .442/.434 |
| KL | .514/.496 | .513/.509 | .522/.547 | .528/.510 |
| Critic | .124/.123 | .091/.094 | .139/.133 | .088/.088 |
| Gradient | .159/.153 | .081/.079 | .154/.153 | .151/.146 |
| Temperature | .113/.115 | .113/.111 | .126/.114 | .115/.123 |
| Other | .151/.146 | .177/.170 | .192/.189 | .174/.172 |
| Total | 1.885/1.856 | 2.328/2.298 | 1.905/1.869 | 1.796/1.768 |

### Engineering trials

The JSON keys cold and hot are round 2, final is the journal-only candidate,
new is a discarded itemgetter gather experiment, and formula is the retained
journal plus diagonal KL path. Run the round 2 profiler as above with
JAX_LOG_COMPILES=1, a private JAX_COMPILATION_CACHE_DIR reused between
processes and JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.1. Cold and warm
totals inside the fixture were 18.924 and 15.829 s over eight checkpoints.
There were 12 and 30 persistent hit messages. Both logs contained 1,126
Compiling messages, including 16 update_actor, eight _learn and four
_sample_sac_actions. These messages are not hardware compile counts.
Production already configures a persistent cache. No evidence supports an
additional recurring gain from ahead-of-time compilation.

All four formula branch, shadow, held-out and training digests matched hot.
Journal hashes now stream during writes, removing 40 post-write file reads
per short fixture. Integrity verification on restore remains. Six writes
of protocol-5 float32 arrays had median local time 0.884 to 0.767 ms for
1 MiB and 23.52 to 15.44 ms for 32 MiB. Do not infer remote savings.
Background snapshots require immutable replay copies or synchronization
and were not implemented.

The direct-division diagonal expression gave 2699446784 versus 2699446528
on the pen stress pair. The retained path reproduces reciprocal multiplication,
singleton axes and staged reductions. Non-qualified distributions or TFP
versions use the original path. A width-128 residual actor, batch 256, keys
4 for observations and 1/2 for parameters, proposal size 0.001, matched all
111 fractions per shape (six test fractions plus range(29,4096,39)/4096).
Median µs per KL over four sweeps were 685/639, 736/719, 724/691, 727/733
in table order. No gain claimed for pen. Python gather substitution left dog
KL at .523 versus .513 seconds and was dropped. Flax and distribution objects
are constructed during tracing. Whole-step jit, scan over adaptive refinement,
vmap, pmap, buffer donation and MJX were screened only. Host simulators,
adaptive discrete decisions, shared parent buffers and lack of multiple
approved devices prevent inferring parity from these benchmarks.

**CPU concurrency.** From main with the same CPU and offline settings run
`python -m infra.nrp.exp3_pilot2_process_profile --horizon 256`, then append
`--balanced`. Each worker reconstructs both tiny parent checkpoints and
runs disjoint complete groups in scratch storage. Per-group order is retained,
including paired members. Compare the sorted map of 20 journal digests,
shadow logs, held-out and final training state. No shared production claim,
concurrent publication or distributed restart is exercised. Results below
are measured seconds, one trial per schedule. The second assay span includes
worker skew. The maximum worker time assumes a synchronized start.

| Dog fixture, 256 raw steps | Two-checkpoint wall | Second span | Second maximum |
|---|---:|---:|---:|
| Serial | 28.15 | 10.56 | 10.56 |
| Two processes | 18.76 | 5.83 | 5.81 |
| Four processes | 19.13 | 7.20 | 4.05 |
| Serial repeat | 27.20 | 10.49 | 10.49 |
| Four balanced | 17.19 | 6.29 | 4.61 |

All five proofs matched. The earlier 80-step trial (before diagonal KL) gave
14.41/10.80/13.19 s at one/two/four processes. A separate dog 32-step thread
prototype serialized global RNG exchanges and kept paired groups together.
Second-trial wall rose from 5.78 to 7.93 s at four threads with identical
canonical rows and shadow fingerprint. No parallel production change.
For two existing workers, four CPU cores are a plausible starting point for
serial dispatch. Two group processes per worker would already occupy four
cores before JAX helpers and I/O. Keep eight for that experiment. Neither
the best workers/GPU nor GPU memory headroom was measured. A single GPU
shared between more JAX processes may serialize dispatch or exhaust memory.

Use --round2 on both existing spot commands with the new external script.
Keep both checkouts clean. Compare setup_seconds, diagnostics.inclusive_seconds,
calls and invalid_by_fraction. First-call timings are included in totals.
Inclusive timers overlap and do not measure GPU kernels. Do not add them.
Baseline equality alone does not qualify controlled learning.

### Planning scenarios and scientific alternatives

Using the prior CPU-transfer assumptions times formula/hot gives 16.5–17.9 h
humanoid, 46.6 h dog, 18.0 h key and 17.3 h pen per parent. These tiny
differences may be noise. Treat Myo as uncalibrated. The key A post-warmup
median resembles dog more than humanoid. A dog sensitivity calculation
leaves all except the 514.7 A/C post-fill minutes unchanged, including the
23.5 min gap, and divides those 514.7 min by 3.14. This gives about 87.5 h
per parent. Neither scenario is a measured forecast. Do not budget on a
15-hour assumption.

Method changes below are proposals only, ranked by potential savings
relative to loss of evidence. Effects use historical dog interval shares
or specified ideal scaling, with unchanged non-assay costs where possible.
Speedups are independent scenarios and must not be multiplied.

| Rank | Proposal | Estimated gain | Affected measurement and risk |
|---|---|---|---|
| 1 | Retain five spaced assays, train all critics | 2.81x at historical costs | Loses ten response points, can miss transient effects |
| 2 | Retain four assays, including both ends | 3.43x at historical costs | Only four adaptation probes, weaker longitudinal inference |
| 3 | Reduce bisections from 12 to 6 | At most 1.58x if half of A/C after fill vanished | Coarser scales, altered skips, KL matching and trajectories |
| 4 | Stop branches at 15k raw | About 1.71x if learning time halves | Removes 20k marker, changes adaptation endpoint |
| 5 | Remove one A cap per capacity | About 1.3x if half of A time removed | Loses dose response and one paired contrast |
| 6 | Subsample diagnostic observations or gradient times | Unknown, small fixture share only | More gradient variance, loss of temporal resolution |
| 7 | Share post-update rollouts across groups | Unquantified | Invalidates independent on-policy trajectories and replay interpretation |

For m assays the historical estimate is (677.4+23.5)/(677.4*m/15+23.5).
If engineering accelerates only the assays, unchanged critic costs take a
larger share. Four assays therefore do not guarantee 15 h. Do not adopt a
protocol change without rechecking the estimand and checkpoint schedule.

### External references checked 2026-12-21

- [JAX persistent cache](https://docs.jax.dev/en/latest/persistent_compilation_cache.html) and [issue 22281](https://github.com/jax-ml/jax/issues/22281) informed the separate cold/hot and tracing checks.
- [JAX asynchronous dispatch](https://docs.jax.dev/en/latest/async_dispatch.html), [control flow](https://docs.jax.dev/en/latest/201/control-flow.html) and [donation](https://docs.jax.dev/en/latest/buffer_donation.html) informed timing boundaries, scan and ownership screening.
- [Flax tracing](https://flax.readthedocs.io/en/latest/migrating/pytorch_to_jax_flax.html) and [TFP multivariate KL](https://github.com/tensorflow/probability/blob/main/tensorflow_probability/python/distributions/mvn_linear_operator.py) informed the staged specialization. Local TFP 0.24.0 JAX equations govern equality.
- [MuJoCo Python rollout](https://mujoco.readthedocs.io/en/latest/python.html) and [dm_control dog source](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/dog.py) informed isolated stepping. Local simulator measurements determine dimensions.
- [SAC](https://arxiv.org/abs/1801.01290), [SimBa paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/741aab8b41a2987867acc9939ad50383-Abstract-Conference.html) and [reference implementation](https://github.com/SonyResearch/simba) informed the distinction between the base algorithm and experimental branch controls. None supplies the measured speedups.

CPU suite at 462a0b4f passed 56 tests and 14 subtests, including both
interruption modes. Two Orbax restore warnings reported sharding metadata
fallback. Formula digests also matched the archived round 2 A2 receipts for
every environment (branch, normalized critic and shadow state). No
full-size GPU numerical equivalence or parallel production resume claim.

## Round 4, 2026-12-21

[CPU receipts and historical audit](exp3_pilot2_round4.json). Code at
04f0b94a, based on 1ced1548. The CPU suite passed 63 tests and 14 subtests
with two Orbax restore warnings. Writer compatibility passed. This candidate
is unqualified on GPUs. No new cluster job or push.

### Controlled KL failure and scope

The owner authorized temporary CPU staging of the historical seed-1 small
humanoid agent bundle, observation statistics and checkpoint-1 calibration
only. The frozen agent came from reference/state/step_000000000_77944a11.
The temporary copy was removed. Orbax needed a CPU mapping for cuda:0.
Normalize the 256 by 67 calibration matrix with the frozen parent statistics.
The normalizer digest was 3c8f9e06a21c4c753536fc79a3de2bc0c240f3c7a45e9006897b8e3ca2509ced.
For the controlled matched stress test add 3e-9 and .001 respectively to
each float32 actor parameter. These are constructed proposals using the real
actor. The original optimizer proposals and failed trial scalars were absent
from the journals.

| Measured CPU value | Before | After |
|---|---:|---:|
| Smaller proposed KL | 1.4920967573e-8 | same |
| Larger proposed KL | .02677948028 | same |
| Zero fraction | 0 | 0 |
| Bisection 11, scale 1/2048 | 7.6392268511e-8 | same |
| Bisection 12, scale 1/4096 | -3.3035732372e-8 | 1.6300803409e-9 |
| Applied scales | both 0, invalid_kl | 1 and 1/4096 |

No NaN or infinity occurred. The trace and log-determinant terms lose
precision when two diagonal Gaussian policies almost agree. The regular
.003 cap on the larger proposal alone succeeded on CPU. This establishes
a concrete failure mechanism, without establishing the exact historical
failure step for A or C. In particular the stress-test target is smaller
than the positive historical proposals. Inspect GPU fraction diagnostics.

Only negative estimates within one float32 epsilon per action coordinate
are re-evaluated from the same Gaussian statistics. For t equal to twice
the log scale ratio the variance term is expm1(t) minus t. Use float64 on
the host for this verification and retain float32 parameters and updates.
No clamping. Original validity checks, cap, search budget and matching
tolerance remain. A verified positive result can change a formerly skipped
update. Historical controlled comparisons, matched pairs, learning outcomes
and downstream returns involving those rows need requalification. This does
not invalidate stock-only records or independent parent critic records.

Historical Myo key audit used all available A/C JSONL files under the
seed-1 checkpoint-1 directories of the two reference regimes. The ninth
group was incomplete. Of 88,020 actor-side entries, 100 were zero and
explicitly skipped for match_tolerance, none invalid, 78,212 partially
scaled and 9,708 full. The receipt's tiny bin is a textual 0.0... scale
with additional digits. Counts are file-level, without reconstructing
committed segment membership. No pen production directory was available.
Each new LATEST.json stores cumulative health and a hardware sample.
Any invalid update flags the group and prints a warning. This threshold
is zero. A legitimate tolerance skip is counted separately.

### Isolation, resources and reproduction

Default serial. --parallel-branches requests four processes, including
the parent as one shard, with groups [0,1,4], [2,3,5], [6,8], [7,9].
Other counts use round-robin whole groups. Only local trusted children
read a private temporary cloudpickle snapshot. It excludes parent replay,
loggers and environments. Children have separate JAX contexts. Pair members
share a journal. Calibration initialization and group writes use file locks.
The parent verifies all committed groups in canonical order and handles
W&B publication. Group identity excludes execution count. A stop reaches
children through an event, with SIGTERM and parent-loss checks. Children
check at interaction boundaries. The supervisor permits up to 840 seconds
for child joins under a 900-second grace. This is a timeout policy, not
a measured worst-case GPU flush bound. A blocked device or publication
can still exceed the grace. Recovery starts from the last committed pointer.
CPU tests abruptly exited a child after a mid-group save, restarted from
two to three processes, and separately resumed a coordinated stop serially.
The application does not resume historical source bindings across commits.

Use a 7% reserve and 8,488 MiB per active context (owner's 8.9 decimal GB
parent measurement used as a child proxy, not a measured child peak).
The allocator fraction is .93 divided by actual contexts. Preallocation
is disabled. These settings cannot enforce aggregate VRAM usage. Allow
six CPU cores per requested parent. At 46,000 / 32,000 / 24,000 MiB
with caps 4 / 3 / 2, default parallel selection is one parent with 4 / 3 / 2
processes respectively. Serial selection retains 4 / 3 / 2 if CPU permits.
This trades parent throughput for latency. Inventory covers visible cards,
budgets against the smallest and uses the JAX default device. This launch
recipe requests one GPU per pod. It does not load-balance additional GPUs.
Use a trusted shared cache directory writable by the runtime user.

Replace the external launcher's inline Python worker-count override with
the following invocation from main in a clean source checkout. Supply the
launcher variables including the full pinned SHA and a fresh pool root.
Use the existing unprivileged execution wrapper. Remove --parallel-branches
for serial. No submission is implied.

    export EXP12_JAX_CACHE_ROOT="$BASE/jax-cache"
    "$P" -m infra.nrp.exp3_pilot2_unified_pool \
      --parent-manifest "$MANIFEST" --manifest-sha256 "$SHA" \
      --source-commit "$COMMIT" --pool "$BASE/pool" --wandb-entity "$ENTITY" \
      --work-seconds "$WORK" --checkpoint-grace-seconds 900 \
      --cpu-count "$CPU" --workers-per-gpu "$N" --parallel-branches --branch-processes 4

For one separately authorized spot comparison, use a new output directory
outside the checkout. This runs one real checkpoint twice, sequentially.
It can take hours. It does not shorten the scientific horizon.

    "$P" -m infra.nrp.exp3_pilot2_spot "$MANIFEST" "$SHA" humanoid-run small \
      "$BASE/spot-humanoid" --seed 1 --paired --branch-processes 4 --cpu-count "$CPU"

Check both receipt files for health, original negative examples, first invalid
scalars, child diagnostics and sampled GPU memory and utilization. One-second
device-level samples may miss peaks and include other GPU users. The serial
trial runs first and can prime the cache. Compare inclusive first calls
separately. Do not treat this order as a controlled GPU speed comparison.

### CPU measurement and projection limits

Run the CPU profiler with PILOT2_PROCESSES=1 and 4. Use --sustained dog-run
for 256 raw steps. The short fixtures matched round 3 for every environment
on all four hashes (branches, normalized critic stream, held-out and training
state). Short serial/four-process seconds per checkpoint were 1.90/5.39,
2.37/6.18, 1.88/5.73 and 1.84/5.72 in humanoid, dog, key, pen order.
The sustained dog two-checkpoint time was 24.283/19.933 s including spawn,
with identical hashes. Child timers do not contribute to parent inner-phase
counters. All experiments used CPU. The measured ratio 0.821 is not a GPU
measurement. A double-buffered device_put plus delayed scalar readback
prototype took 25.033 s with identical hashes. It was discarded.

Mapping two independent SAC proposals with vmap changed bytes in 66/74/73/75
output leaves summed over both members. The receipt records leaf counts and
serial/mapped microseconds per pair. No vmap path is enabled. MuJoCo 3.6
rollout with four threads matched every full-physics state on ten fixed
128-step control sequences per environment. Dog took 131.6 versus 40.0 ms.
Policy feedback, wrappers and resets are missing. Do not substitute this
open-loop kernel for the closed-loop assay.

**Illustrative hours only.** Anchor dog at the earlier optimistic 46.6 h.
Keep the observed 23.5-minute inter-assay gap for each checkpoint and apply
the measured sustained dog ratio to the remainder. For humanoid, use an
active-control scenario by replacing 150.9 historical A/C minutes with
60.0 times the dog A/C-to-stock ratio (514.7/68.2). Scale the old 17.2 h
midpoint by that revised span divided by 266.3. For key scale dog by the
ratio of mean measured A post-fill times, 74.76/78.41. Pen has no anchor.
Use the prior 17.3 h and the key scenario as two sensitivity cases. For
non-dog tasks assume 18 minutes of fixed work per checkpoint.

| Environment | Serial h | Parallel h |
|---|---:|---:|
| Humanoid, active-control scenario | 36.7 | 31.0 |
| Dog | 46.6 | 39.3 |
| Myo key | 44.4 | 37.3 |
| Myo pen, two cases | 17.3 / 44.4 | 15.0 / 37.3 |

These scenarios are not confidence intervals or booking guarantees. The
round 3 conservative dog case of 87.5 h would still take about 72.9 h.
At 39.3 h, preserving 5.875 fixed hours leaves 9.125 hours for 33.4 hours
of branch work, requiring another 3.66x. Five assays give about 17.0 h,
four about 14.8 h, assuming all critic updates remain and equal assay cost.
Both sacrifice temporal coverage. No assay, checkpoint, matching or
trajectory changes were implemented.

Sources checked 2026-12-21. [TFP 0.24 multivariate KL](https://github.com/tensorflow/probability/blob/v0.24.0/tensorflow_probability/python/distributions/mvn_linear_operator.py)
informed the cancellation analysis. [JAX allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html)
and [cache](https://docs.jax.dev/en/latest/persistent_compilation_cache.html)
informed the allocator and cache settings. [MuJoCo rollout](https://mujoco.readthedocs.io/en/stable/python.html)
and [dm_control humanoid](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/humanoid.py)
informed the physics boundary. [Flax](https://flax.readthedocs.io/en/latest/migrating/pytorch_to_jax_flax.html)
and [SimBa](https://github.com/SonyResearch/simba) informed the model comparison.

## Round 5, 2026-12-21

[CPU receipts](exp3_pilot2_round5.json). Base ca75f252. No GPU run, cluster
job or push. All timings are CPU wall seconds on a laptop (JAX 0.4.34,
NumPy 1.26.4, MuJoCo 3.6.0) unless labelled otherwise. CPU-to-GPU transfer
is an assumption, not a measurement.

### Five-assay protocol

Owner decision 2026-12-21: each parent keeps all 15 critic-training
positions and runs the 12-branch assay at five of them. The protocol is
`exp3-pilot2-unified-v2-5assay` and is the default for new pools.
`exp3-pilot2-unified-v1` (15 assays) stays selectable with `--protocol`.

Rule, fixed before any v2 run and without looking at results: include the
first and last positions and place the others symmetrically at the
quartiles of positions 1 to 15, rounding half away from the midpoint:
8 + round(3.5 k) for k = -2..2. Positions **1, 4, 8, 12, 15** (critic
updates 66,001; 264,001; 528,002; 792,002; 990,002; fractions 1/15, 4/15,
8/15, 12/15, 1). Gaps are 3, 4, 4, 3 positions. The schedule is the single
constant `ASSAY_POSITIONS` in `experiments/exp12/exp3_pilot2_unified_contract.py`;
`test_assay_schedule_is_frozen` fails if the count or positions change.

At a critic-only position the runner trains to the position, records it as
completed with one durable save and prints `CHECKPOINT_CRITIC_ONLY`. It
binds no assay input. `evaluation_step` rejects an assay binding at a
critic-only position. The protocol is carried by the pool binding
(`POOL.json` and `DONE.json`), the parent `extra_state` (v2 only, so v1
state stays byte-compatible), every branch journal binding and the W&B
run ID (v1 IDs unchanged). A restart under another protocol fails. The
aggregator reads the pool protocol and requires exactly its assay
directories. The spot script takes `--protocol` and `--position`.

Evidence (`tests/test_exp3_pilot2_unified_integration.py`, real 15-position
contract on the tiny fixture): v1 and v2 give identical critic (shadow)
records, final training fingerprint and training fingerprints at all 15
positions, and identical branch rows at the five shared positions. A
deliberate change to the critic-only path fails the test. An interrupted
v2 run (stopped at critic-only position 2, then inside the position-8
assay) equals an uninterrupted v2 run with per-interaction saves. Serial
and four-process v2 give identical rows, critic records and state on the
real humanoid simulator (`test_five_assay_serial_matches_parallel`).

### Per-assay CPU phases

Fixture: real simulators, two assay positions, 256 raw steps per branch,
replay minimum 64 transitions (the production 1:2 warmup-to-branch ratio),
width-8 actor. Seconds per assay position (two-position mean, so the first
includes compilation). Measured, one trial per cell. Update rows include
their KL search; "of which KL" is the KL part across all rules.

| Phase, CPU s per assay | Humanoid | Dog | Key | Pen (A/B only) |
|---|---:|---:|---:|---:|
| Replay warmup, before cache | 0.49 | 0.98 | 1.28 | n/a |
| Replay warmup, shared cache | 0.08 | 0.13 | 0.16 | 0.10 |
| Capped A updates | 3.62 | 3.61 | 3.64 | 3.87 |
| Matched C updates | 1.33 | 1.34 | 1.35 | n/a |
| Stock B updates | 0.30 | 0.32 | 0.32 | 0.34 |
| of which KL search | 3.64 | 3.69 | 3.72 | 2.75 |
| Post-warmup collection | 0.48 | 0.99 | 1.21 | 0.53 |
| Gradient diagnostics | 0.18 | 0.16 | 0.17 | n/a |
| Critic training per position | 0.20 | 0.17 | 0.18 | 0.21 |
| Checkpoint writes (parent + journal) | 0.18 | 0.20 | 0.17 | n/a |
| Position total, before cache | 7.69 | 9.54 | 9.34 | n/a |
| Position total, shared cache | 7.24 | 8.82 | 8.02 | n/a |

Before the matched-pair fix (finding 1), pen matched pairs stopped at every
tried horizon, so this table has pen's eight single-branch groups only. After
the fix the full pen fixture completes in 15.6 s for both positions (measured). Branch,
critic and state digests were identical before and after the cache.

### Speed changes and their effect

| Change | Result-identical evidence | Measured CPU effect | Kept |
|---|---|---|---|
| Shared pre-update warmup (`warmup_cache.pkl`, `PILOT2_WARMUP_CACHE=0` disables) | Rows and full canonical final branch state equal in all four environments and across four processes; nine adoptions per assay | Position total -6% humanoid, -8% dog, -14% key | Yes |
| Cost-balanced shards for 2, 3, 4 processes | Group identity excludes sharding; serial = parallel tests | Estimated bound dog 3.37x to 3.43x, humanoid 3.42x to 3.79x (4 processes); dog 2.16x to 2.93x (3) | Yes |
| Persistent compile cache in children (already configured in production with `EXP12_JAX_CACHE_ROOT`) | Cache reuses identical executables | Child run 8.0-8.9 s to 5.7-6.4 s per assay; dog fixture 1.22x to 1.30x | Already default |
| Persistent worker processes across assays | Not built | Saves about 2.1 s spawn and import per child per assay (measured); negligible against hour-long assays | No |
| Shared read-only replay for children | Not built | Children never receive the parent replay; branch replay is private | No |

Historical replay warmup (51.5 / 71.0 min per group, humanoid / dog) was
dominated by the old 100-interaction journal cadence: large-critic groups
took three to four times as long as small-critic groups before their first
update, and the main size-dependent pre-update work is model
serialization in each of the 48 snapshots (estimate from round 3 segment
times; per-save costs were not logged). Round 1 moved unified
snapshots to every 1,000 interactions. The remaining warmup is identical
across all groups of an assay (same seed, actor, key, statistics and
simulator; no model update before the replay minimum), so it is now
collected once per process and shared.

**Why integrated parallelism gave 1.22x against 1.58x isolated.** Measured
on the dog fixture: each child needs 2.0 to 2.2 s to start Python and import
JAX, then compiles its programs again in every assay (child run 8.0-8.9 s
against 4.5 s for the warm parent shard of the same size). The isolated
prototype started once for two positions. With the production compile
cache, children took 4.5-6.4 s and the fixture reached 1.30x (serial 22.6 s,
four processes 17.4 s; per-assay wall 10.2 s against 7.5 s, 1.37x). The
remaining overhead is fixed per assay, a few seconds, so it disappears
against hour-long production assays. Without it the fixture's steady
state is about 2.4x (serial assay wall over the warm parent shard time;
estimated). GPU contention between four processes is unmeasured.

Results-changing ideas, not implemented:

| Idea | What changes | Possible speed-up | Risk |
|---|---|---|---|
| Fixed interaction horizon for matched pairs (alternative to the implemented `MATCHED_PAIR_END`) | Both members stop after RAW_STEPS / action repeat interactions; neither need reach 20,000 raw steps | None | Final marker below the raw horizon for both members |
| float64 KL for tiny matched targets | KL values and accept/reject decisions near 1e-8 | None (correctness) | Changes matched scales |
| XLA command buffers (CUDA graphs), [openxla.org/xla/command_buffer_tutorial](https://openxla.org/xla/command_buffer_tutorial), checked 2026-12-21 | Kernel launch path; kernels should be identical | Unknown; targets many small kernels | Needs GPU parity test; JAX 0.4.34 defaults unverified |
| CUDA MPS for several processes per GPU, [docs.okd.io NVIDIA GPU architecture](https://docs.okd.io/4.16/hardware_accelerators/nvidia-gpu-architecture.html), checked 2026-12-21 | Node-level GPU sharing | Unknown | Needs cluster admin; a fault affects all clients |
| Fewer bisection steps, shorter branches, fewer caps | Scientific protocol | 1.3x to 1.7x (round 3) | Protocol change |

Sources rechecked 2026-12-21: [JAX GPU memory allocation](https://docs.jax.dev/en/latest/gpu_memory_allocation.html),
[JAX persistent cache](https://docs.jax.dev/en/latest/persistent_compilation_cache.html),
[JAX issue 15926 on memory fraction](https://github.com/jax-ml/jax/issues/15926)
and [NVIDIA JAX toolbox GPU performance notes](https://docs.nvidia.com/jax-toolbox/performance-profiling/gpu-performance).
No new MuJoCo, TFP, Flax or SimBa item applies beyond the round 3 and 4
screens.

### Final pass findings

| # | Finding | Evidence | Action |
|---|---|---|---|
| 1 | **Myo matched pairs can stop at the horizon.** A terminal sub-step gives a one-raw-step interaction. After the first update the two members act differently, their raw counts drift while interactions stay in lockstep, and the runner raises "matched branch interaction schedules diverged at horizon". Deterministic, so a resumed parent fails again. | Pen fixture: 63 one-step interactions, failure at horizons 128 to 256. Key fixture: 48 one-step interactions; it completed by chance. Hypothesis, not verified: this may explain why no complete myo checkpoint exists in the old pool. | **Fixed in `351cbd64`.** `MATCHED_PAIR_END` (`exp3_pilot2_design.py`): the pair keeps interaction and update lockstep and ends when its first member reaches 20,000 raw steps. The other member keeps its shorter raw count and writes its final return marker on a `pair_end` row; the aggregator counts it at the horizon. Dog and humanoid pairs always reach the horizon together, so their records are unchanged (digests identical). `test_exp3_pilot2_matched_horizon.py`: pen and key pairs at horizons 160 to 256 and two seeds, resume inside a pair, serial equals four processes; 5 of its 6 tests fail on `09ccbb7c`. |
| 2 | KL cancellation is corrected only for negative values. Positive values near 1e-8 carry the same float32 error, so matched targets at that size are decided by rounding noise (tolerance 1e-7 absolute). | Round 4 trace: 1.49e-8 target, -3.3e-8 raw error. | Listed (float64 KL changes results). |
| 3 | Non-finite metrics stop a group at the journal write (`allow_nan=False`) without recording the value. | Code reading. | Listed; fail-closed. |
| 4 | Any child death (including GPU out-of-memory) stops all workers in the pod; the job restarts and resumes from committed pointers. A repeatable OOM loops. | `run_parallel`, reshard test. | Listed; lower `--branch-processes` if it repeats. Per-child VRAM is still a parent-size proxy (8,488 MiB). |
| 5 | A fixed pool path in `infra/nrp/exp3_pilot2_jobs.py` would hold a v1 `POOL.json`; binding a v2 pool there fails closed. | `bind_pool`. | Use a fresh pool directory. |
| 6 | `JOB_COUNT` in the contract is unused; `exp3_pilot2_actor.kl_evaluator` is only a test reference. | grep. | Listed, kept. |
| 7 | The integration, profiler and spot code assumed 15 assays or one protocol. | Fixed in this round. | Fixed with tests. |

### Projected parent hours (estimated)

Anchors are the round 4 serial 15-assay CPU-transferred hours. Fixed
critic time is 15 positions times the measured historical L40 gap
(23.5 min dog, 18 min others), kept for all 15 positions. Branch work per
assay is (anchor - fixed) / 15, times five assays, times the measured CPU
warmup-cache ratio (key used for pen; two-thirds of that benefit in
parallel mode, where four groups produce a warmup). Parallel columns divide
branch work by the measured CPU per-assay ratio (1.37x) or the derived
steady-state ratio (2.4x).

| Environment | Fixed critic h | Serial h | Parallel 1.37x h | Parallel 2.4x h | Fits 15-20 h |
|---|---:|---:|---:|---:|---|
| Humanoid, active control | 4.50 | 14.6 | 12.0 | 8.8 | Yes |
| Dog | 5.88 | 18.4 | 15.3 | 11.2 | Yes, if the anchor holds |
| Dog, round 3 conservative | 5.88 | 31.0 | 24.7 | 16.6 | Only at 2.4x |
| Key | 4.50 | 15.9 | 13.3 | 9.5 | Yes |
| Pen, two cases | 4.50 | 8.2 / 15.9 | 7.3 / 13.3 | 6.1 / 9.5 | Yes |

What blocks a firm answer: no GPU measurement of any assay under the
current code, unmeasured GPU contention with four processes, and the dog
anchor range.

### Launch and spot commands (not run)

From `main` in a clean checkout at the pinned commit, with a fresh pool
directory:

    export EXP12_JAX_CACHE_ROOT="$BASE/jax-cache"
    "$P" -m infra.nrp.exp3_pilot2_unified_pool \
      --parent-manifest "$MANIFEST" --manifest-sha256 "$SHA" \
      --source-commit "$COMMIT" --pool "$BASE/pool-$COMMIT" --wandb-entity "$ENTITY" \
      --work-seconds "$WORK" --checkpoint-grace-seconds 900 \
      --protocol exp3-pilot2-unified-v2-5assay \
      --cpu-count 24 --workers-per-gpu 1 --parallel-branches --branch-processes 4

| Card | Recommended | Contexts x 8,488 MiB proxy | CPU |
|---|---|---|---|
| 46 GB (L40, A40, L40S) | 1 worker, 4 processes | 4 (33,952 of 42,780 MiB) | 24 |
| 32 GB | 1 worker, 3 processes | 3 (25,464 of 29,760 MiB) | 18 |
| 24 GB | 1 worker, 2 processes | 2 (16,976 of 22,320 MiB) | 12 |

The resource layout clamps processes and workers to these values anyway.
For more parents per GPU at lower per-parent speed, drop
`--parallel-branches` and use `--workers-per-gpu` 4 / 3 / 2.

One real assay position, serial then four processes, compared record by
record, with peak GPU memory, mean GPU use and wall time in each receipt.
Dog is the critical path. It takes hours (critic training to position 1
plus two assays):

    "$P" -m infra.nrp.exp3_pilot2_spot "$MANIFEST" "$SHA" dog-run small \
      "$BASE/spot-dog-v2" --seed 1 --paired --branch-processes 4 --cpu-count 24 \
      --protocol exp3-pilot2-unified-v2-5assay --position 1
