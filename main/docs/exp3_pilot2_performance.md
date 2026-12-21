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
