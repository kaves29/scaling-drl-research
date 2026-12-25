# Official Exp2 speed comparison

Use two clean, local checkouts with unchanged dependencies. BASELINE must point to
bf54da401e37f896352d41ef5a8dc57aeb528d13 (GitHub baseline). CANDIDATE must
be a descendant on exp2-speed-v2. Neither path includes the main/ suffix.
The baseline can be a detached checkout. The instrument runs outside the imported
training code. It neither claims production identities nor submits jobs.

Within an approved Delta allocation exposing one A100, activate the same Python
environment for both revisions. Export BASELINE, CANDIDATE, OUT (a new absolute
scratch directory), and PHYSICAL_GPU_INDEX (the allocated host index used by
both DCGM and nvidia-smi). Confirm their mapping with the administrator when
CUDA_VISIBLE_DEVICES is remapped. Require dcgmi and access to profiling fields
1002 (SM active) and 1005 (DRAM active). Keep production outputs separate.

    bash "$CANDIDATE/main/infra/delta/speed/delta.sh" --case LLS
    # For the full matrix omit --case. Use a new OUT for each invocation.

Each case runs both revisions for 35 minutes each, with cold start included.
Nine cases take 10.5 hours plus teardown. The two mixed triples cover both
ratios. Repeat using --environment dog-run to compare to the prior task.
Default hopper-hop has a 25k raw-step first checkpoint. At low rates even
that checkpoint may not finish. A partial checkpoint is censored, never zero.
Use a longer independent qualification before extrapolating to a full run.
Repeat pairs in reverse order to check warm filesystem effects.

For an MPS comparison, use a separate approved allocation with an existing,
verified MPS server, set MODE=mps, CUDA_MPS_PIPE_DIRECTORY and a new OUT.
Verify client PIDs with site tooling. The script does not start or stop MPS.
Per-process memory may be unavailable under MPS. A configured pipe alone
does not establish actual MPS usage.

Each case writes summary.json, raw DCGM and NVIDIA samples, event timestamps,
offline worker logs and isolated disposable training outputs. Each worker reports
every 20 updates and on checkpoint boundaries. Rates can undercount by up to
19 updates at cutoff. An interrupted worker output is never a production resume
source. DRAM active is a utilization fraction, not measured GB/s. Validate GPU
mapping and missing samples before using results. No W&B online overhead is
measured. Failures invalidate the pair.

For offline CPU parity, run from each checkout's main/ with JAX_PLATFORMS=cpu,
WANDB_MODE=offline, PYTHONPATH pointing first to that checkout's main/ then the
candidate tests directory, and a new absolute RECEIPT path per run.

    python -m unittest test_speed_trajectory
    diff -qr "$FIRST_RECEIPT" "$SECOND_RECEIPT"

Compare two baseline receipts first, then compare each candidate to the first.
The fixture uses tiny CPU networks and simulated environments. Run
python -m unittest tests.test_speed_restart from the candidate main directory.
The optional macOS durability adapter uses F_GETPATH with TMPDIR=/private/tmp
and main/ on PYTHONPATH. It runs the original assertions without Linux procfs.

## Cost model at batch 256

For the non-CDQ DMC and MyoSuite configurations, each residual block has
two projections, W to 4W and back (scale_rl/networks/layers.py).
Count P=8DW² interior weights and F=2BP FLOPs per forward. Each shadow
costs about 4F (target, prediction, two backward products). The reference
costs about 6F, including the actor loss critic forward and action derivative
(scale_rl/agents/sac/sac_update.py). For each architecture the following
figures count the reference and both shadows per reference update.

| Reference | Weight count | Interior GFLOP | Interior GEMM operations | Adam + target traffic model |
|---|---:|---:|---:|---:|
| D2W512 | 83.89M | 176.1 | 72 | 3.36 GB |
| D4W1536 | 155.19M | 395.1 | 96 | 6.21 GB |

Traffic assumes 7 FP32 words per parameter for Adam (gradient and three
state reads, three writes) plus three for target averaging. This is logical
traffic. Cache and fusion may reduce HBM transactions. Activations, GEMM
operands, LayerNorm, actor, input/output layers, diagnostics and checkpoint
work are extra. The GEMM count estimates kernel demand, not observed launch
counts. Cross-check XLA traces before attributing stalls to launch overhead.
The reference also computes churn, optional KL and periodic gradient cosine.
The two target actor paths use different random keys. Sharing samples would
violate the protocol. Reusing distribution intermediates across JIT boundaries
would require additional parity evidence.

For nL large and nS small workers at reference rates rL and rS, sum
395.1*nL*rL + 176.1*nS*rS GFLOP/s and 6.21*nL*rL + 3.36*nS*rS GB/s.
At 20.6/29.2 updates/s, LLS implies 21.4 TFLOP/s and 354 GB/s, LSS 18.4
TFLOP/s and 324 GB/s. These exclude checkpoint work and use full wall time.
The A100 40GB nominal dense TF32 and HBM ceilings are 156 TFLOP/s and
about 1555 GB/s (NVIDIA A100 datasheet). Neither aggregate model establishes
saturation. GEMMs can be compute-bound, Adam and normalization bandwidth or
launch-bound, and interaction barriers latency-bound. The supplied 6% hashing
share bounds a hashing-only improvement to 1/0.94 = 1.064x even with perfect
overlap and no contention. These figures are analytic, not GPU measurements.

The harness checks every complete update in the common prefix of each worker
pair, masking only source_sha256. It stops on mismatches, gaps or duplicate
IDs. A matching prefix cannot certify the unobserved tail or full GPU resume.
The candidate includes the 4294a57 test-only pin on top of bf54da4.
