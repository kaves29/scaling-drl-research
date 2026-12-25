# Experiment 3 Pilot 2 Wave 2 — candidate, not launch qualified

Base: 15d3a4715e74a45c772f14876660375815f4402e (owner's Wave 1 handoff).
Wave 1's eight Jobs and immutable admissions must remain unchanged.

The new candidate inventories the 17 identities absent from the 19-parent
Wave 1 admission. It admits only compatible, transfer-verified original Exp1
parents using the existing frozen admission contract. Hopper-hop is explicitly
blocked: its official shorter endpoint is incompatible with that contract and
needs an owner-reviewed scientific decision. The other missing identities are
not assumed available. No source or checkpoint provenance is forged.

For an eligible identity, the new pool claims it, uses HeldoutReplayPilot to
initialize the fixed Exp1 actor/replay and two fresh shadows and collect the
held-out dataset, retains the initial fresh probe, then uses the existing
offline paired-shadow update code until exactly the first checkpoint at 66,001
updates. It does not execute the Exp2 evaluation or subsequent updates. It
saves, reconstructs and restores this checkpoint, checks its payload and full
tree digest, then invokes the existing Pilot 2 branch runner. A separate pool
and output root are mandatory. Two workers per job reuse the existing claim,
refill, DONE and idle-exit implementation. No live jobs were created.

## Qualification before any production manifest
- Inventory the actual NRP Exp1 manifest(s) and transfer receipts. Report
  missing/incompatible identities, without replacing them.
- Run the new inventory tests and existing Pilot 2 tests in the project Python
  environment. Confirm clean source compatibility and compile the new modules.
- Run a real, CPU-mapped engineering fixture for initialization, short update
  loop, interruption/resume and branch integration. A reduced fixture is not
  a production parent. Compare prefix training state and sampled batch hashes
  with the source Exp2 path, including the initial probe and RNG.
- Qualify the actual exact-checkpoint restore, W&B behavior and L40 memory for
  the combined preparation plus branch workload. The Wave 1 user-reported
  memory test alone does not establish this workload's peak.
- Review the launch manifest, separate plan digest and output root, source
  bundle, storage capacity, node selection, existing work and dry-run before
  submitting eight one-L40 jobs. Do not submit a partial plan without approval.

At publication, code review, CPU tests and GPU tests have not been executed.
This is a candidate implementation, not a production launch receipt.
