# Experiment 3 Pilot 2 unified implementation plan

Candidate only; not authorized for production until CPU and GPU qualification.

**Amendment, 2026-12-21 (owner decision):** new pools default to protocol `exp3-pilot2-unified-v2-5assay`. All 15 critic-training positions still run, but only positions 1, 4, 8, 12 and 15 (`ASSAY_POSITIONS` in `experiments/exp12/exp3_pilot2_unified_contract.py`) run the 12-branch assay: 80 parent/assay evaluations and 19.2M raw evaluation steps. Protocol `exp3-pilot2-unified-v1` (all 15 assays, as described below) stays selectable with `--protocol`. The pool, parent state, branch journals and W&B run IDs carry the protocol, so the two cannot mix. See `exp3_pilot2_performance.md`, Round 5.
Approved population: dog-run, humanoid-run, myo-key-turn, myo-pen-twirl; seeds 1 and 2; D2W512 and D4W1536 reference regimes. All 16 original Exp1 parents must pass the unchanged replay admission contract. No old Exp2 checkpoint reuse. 15 checkpoints derived from each parent's critic-update budget; 240 parent/checkpoint evaluations, 12 unique branches per evaluation (stock sharing only as already defined), 20,000 raw steps per branch; 57.6M raw evaluation steps. Ten separate one-L40 jobs with two workers per GPU; idle workers release claims and exit. No production submission in this change.

Implementation: leave source Exp2 training files untouched; construct the same HeldoutReplayPilot and reuse its paired shadow updates, fixed original reference and frozen replay. Preserve initial probe. Replace the scheduled Exp2 branch assay with Pilot A/B/C; use a separate root, save pending training state before each assay and commit completed prefix after success. Restore exact state and journals on interruption. Capture and restore external RNG and verify fixed reference and shadows. Keep raw interaction/optimizer records and scalar W&B histories with distinct checkpoint IDs. Completed group snapshots retain final counters and returns rather than full branch replay/model state. NRP is the only destination for scientific payload.

Verification tasks:
- CPU population/axis contracts and existing runner/actor/lock/journal/W&B unit tests.
- Add actual multi-checkpoint interrupted vs uninterrupted integration, using tiny SAC fixtures; verify full model and RNG equivalence and all 12 branches at both checkpoints.
- Add longitudinal aggregation with paired seed deltas and sample standard deviations, separate reference regimes and combined stratum means; never count shared baselines as independent.
- Reverify Exp1 bytes and full-size restoration on NRP, CPU smoke and L40 two-worker qualification, disk estimates and W&B upload integrity.
- Generate 10 manifests with --unified, using original parent manifest SHA as admissions digest; dry run only until gates pass.

Status: source candidate includes longitudinal return aggregation, paired contrasts, scalar actor/critic/temperature diagnostic histories, and a two-checkpoint real-model interruption fixture. All test execution and review gates remain outstanding. Use the CPU test command in the handoff, then qualify with real parents. No GPU launch yet.
