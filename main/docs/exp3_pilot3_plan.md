# Experiment 3 Pilot 3 Implementation Plan

**Goal:** Code the go/no-go pilot: does the larger critic have weaker "brakes" than the smaller one, and is that what makes its actor worse?

**Architecture:** Read finished official Experiment 2 states (reference actor, replay, small and large shadow critics). Test A compares each critic's claimed gain from less actor noise with rollouts. Test B trains copies of the actor against frozen mixes of the two critics. A gate script turns the result files into GO, NO-GO or INCONCLUSIVE.

**Tech Stack:** Python, JAX 0.4.34, Flax 0.8.4 (the repo's pins, unchanged).

**Spec:** [exp3_pilot3_design.md](exp3_pilot3_design.md), as amended below.

## Global Constraints

- Branch: `exp3-mechanism-pilots` (existing). No new branch. No PR. No force-push. Never touch `exp2-official` or `main`.
- No compute submission, cancel or retry without the owner's approval of that job. Stop and send the owner a submission plan first.
- Saved Experiment 2 files are read-only.
- No change to optimizer, precision, batch size or SAC losses. No new dependency.
- Environments: dog-run, humanoid-run, myo-key-turn, myo-pen-twirl. Seeds 3, 4, 5. Reference small and large. 24 parents.
- Test A: noise 0.5x, 1x, 1.25x; 800 start states; 460 decisions, episode time limit lifted; discount 0.99 (dog-run, humanoid-run) and 0.95 (the two hand tasks), each critic's training discount (owner, 2026-12-25); 64 actions per state for the critic.
- Test B: arms 0-5; 2,000 actor updates; saved at 200, 500, 1,000, 2,000; main point 1,000; 40 evaluation episodes, noisy and mean action.
- Thresholds are frozen before any result is read.

## Amendments to the design (owner to confirm)

1. Four environments, not two. Pilot 2's frozen-critic return gap included the hand tasks; only the extra-noise effect was absent there. Test A measures noise, so including them lowers the chance of GO.
2. Pass lines scale from 12 parents to 24 with the same shares: 10/12 -> 20/24, 9/12 -> 18/24; each environment at least 4/6.
3. Arms 6 and 7 (locked noise) dropped.
4. Replacement rule: a parent that is missing, or whose untouched return is within 3 standard errors of a random policy, is replaced by the next seed for both references, decided before any Test A or B result.

Run count: 72 Test A rollout sets, 120 short actor trainings, 144 actors evaluated, 0 new full runs. If critics are missing: up to 24 critic retraining runs (ask first).

## Review Focus

- **Reward or Q scale:** critics trained on scaled rewards must be compared with rollout returns in the same units, or Test A is meaningless. Expect: the scale is read from the parent's saved state and applied; a test fails if it is ignored.
- **Observation normalizer:** actor and critic must see the inputs they trained on. Expect: hard error on mismatch.
- **Wrong or partial checkpoint** (hash mismatch, replay missing, unfinished run): hard error, never a silent skip.
- **Action squashing:** the line/brakes split is taken at `tanh(mean)`, with actions kept in [-1, 1].
- **Resume:** a killed job must not mix results from two code commits or overwrite finished parents.

## Files (all new, under `main/`)

| File | Job |
|---|---|
| `experiments/exp12/exp3_pilot3_load.py` | Load one parent |
| `experiments/exp12/exp3_pilot3_critic.py` | Line/brakes split |
| `experiments/exp12/exp3_pilot3_tests.py` | Test A and Test B |
| `experiments/exp12/exp3_pilot3_gates.py` | Pass/fail |
| `tests/test_exp3_pilot3.py` | All tests |

Reuse from `experiments/exp12/exp3_pilot.py`: `action_q`, `alignment`, `bridge`, `rollout`, `evaluate`, `EvaluationEnv`. From `envs.py`: `env_restore_state`, `restore_env`.

---

### Task 1: Load a parent

**Produces:** `load_parent(run_dir: Path, expected_commit: str) -> Parent(identity, agent, shadows: dict[str, critic], replay_observations, reward_scale)`.

- [ ] Write `test_load_rejects_bad_hash` and `test_load_rejects_missing_replay` (both `pytest.raises(ValueError)`), and `test_load_round_trip` on a tiny state written by `OnlineExp2._save_shadow` (restored parameters equal the saved ones). Run: `python -m pytest tests/test_exp3_pilot3.py -q`. Expect FAIL.
- [ ] Implement. Official states use manifest protocol `online-reference-policy-v1`; the old `load_shadows` accepts only `exp1-final-replay-v1`, so do not reuse its identity check.
- [ ] Confirm the agent and network code on this branch can read states written at `954b51e`; report any difference before continuing.
- [ ] Run tests (PASS), commit.

### Task 2: Line and brakes

**Produces:** `smoothed_slope(q, obs, mu, std, key, n=64) -> g`; `mixed_q(q_line, q_brakes, obs, a, mu, g_line, g_brakes) = q_line(mu) + g_line.(a-mu) + [q_brakes(a) - q_brakes(mu) - g_brakes.(a-mu)]`.

- [ ] Tests: `mixed_q(q, q, ...) == q(a)` to 1e-5; with two hand-made quadratics, the mix has the slope of the first and the curvature of the second.
- [ ] Implement, run, commit.

### Task 3: Test A, price of noise

**Consumes:** `Parent`. **Produces:** `test_a(parent, out_dir)` writing per parent: real gain `G` and its standard error, claimed gain `G_hat` for small and large, action-value spread, and the 1.25x check.

- [ ] Test: on a two-state toy problem with exact Q, claimed gain equals real gain within 1e-4 (performance-difference identity, entropy counted on both sides).
- [ ] Test: doubling `reward_scale` handling is detected (claimed and real stay in the same units).
- [ ] Implement, including the rule: if `|G| < 3 SE`, double the start states once; still unclear counts as a fail.
- [ ] Run, commit.

### Task 4: Test B, the swap

**Produces:** `test_b(parent, out_dir)`; arms 0 untouched, 1 small/small, 2 large/large, 3 large line + small brakes, 4 small line + large brakes, 5 large/large with temperature `alpha * spread_large / spread_small`.

- [ ] Tests: all arms start from identical actor weights; critics are unchanged after training; arm 0 has no updates.
- [ ] Implement with the existing SAC actor loss, temperature frozen, states from saved replay. Also evaluate mean-action and noise crosses of arms 1 and 2, and the 25/50/75/100% mean-action path.
- [ ] Run, commit.

### Task 5: Gates

**Produces:** `gates(rows) -> {"decision": "GO"|"NO-GO"|"INCONCLUSIVE", "lines": {...}}`.

- [ ] Tests with made-up tables: all pass gives GO; 19/24 on any line gives NO-GO; a failed validity check gives INCONCLUSIVE; fewer than 24 parents raises.
- [ ] Implement: validity (arm 0 within 5%; arm 2 below arm 1 in 20/24, median gap at least 10%); Gate A (large claim below small 20/24, median ratio <= 0.8, large claim below real 20/24, direction holds after spread scaling 18/24, each environment 4/6); Gate B (median brake share >= 0.5, 90% bootstrap lower bound > 0.25 resampling environment-seed pairs, share > 0 in 20/24, arm 5 closes < half).
- [ ] Run, commit.

### Task 6: End-to-end check and submission plan

- [ ] CPU run on one tiny made-up parent through Tasks 1-5; no GPU, no W&B upload.
- [ ] Full existing test suite still passes.
- [ ] Write the submission plan: cluster, pinned commit, file paths, one-parent timing trial first, expected hours, hard cap 40 GPU-hours, what gets copied. **Stop. Send it to the owner.**

## Stage rule (fixed by the owner on 2026-12-25, before any result)

Stage 1 is dog-run and humanoid-run (12 parents). Stage 2 is the two hand tasks (12 parents). Same code, seeds and settings.

| Stage 1 result | Meaning | Action |
|---|---|---|
| Clear pass | All original 12-parent lines pass (10/12, 9/12, each environment 4/6, validity checks) | Run stage 2 as parents become ready |
| Partly there | Not a clear pass, but the large critic's claimed gain is below the small critic's in at least 8/12 AND median brake share is above 0.25 | Wait for all 12 stage-2 parents, run them, then decide |
| No signal | Anything else | Stop |

- Test B runs in stage 1 if Test A has the large critic below the small one in at least 8/12; below that, stop.
- A failed validity check is INCONCLUSIVE, not a result in the table.
- Stage 1 is never a GO. The final GO needs all 24 parents and the 24-parent lines.
- If Experiment 2 does not finish a stage-2 run, the cost of running it ourselves goes to the owner first.
