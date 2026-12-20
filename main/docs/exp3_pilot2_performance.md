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
