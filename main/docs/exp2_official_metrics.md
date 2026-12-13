# exp2-official-v1 metric inventory

As of 2026-12-10. Sources: `experiments/exp12/official_exp2.py`, the inherited `experiments/online_exp2.py`, `experiments/exp12/online_exp2_pilot.py` and `experiments/exp12/trainer.py`. The test `tests/test_official_exp2.py` checks the held-out keys and the per-checkpoint array keys.

## Schedule

`official_exp2_queue.schedule(environment)` sets each environment's step schedule. It uses the Exp1 raw budget from `scripts/check_exp12_campaign_inventory.budget`: 500,000 raw steps for `swimmer-swimmer15` and `hopper-hop`, and 1,000,000 for the other eight environments. Checkpoints fall at `budget*i/20` raw steps for i = 1..20. Interactions equal raw steps / 2. `validate()` rejects any config that differs from this schedule.

## Reference training (primary W&B run, inherited unchanged)

| Key | Source |
|---|---|
| `train/*` losses, entropy, temperature and the other update metrics | `Exp12Trainer` update logging, as in Exp1 |
| `eval/avg_return`, `eval/avg_length`, `eval/avg_success` | `Exp12Trainer._evaluate`, as in Exp1 |
| Critic measurement scalars and masks | `Exp12Trainer.critic_measurements`, only when the config enables them |
| `metrics_rows` (`env_step` snapshots) | `Exp12Trainer`, saved with the run state |

## Learning branches (primary W&B run, inherited from the Exp2 pilot)

| Key | Source |
|---|---|
| `branch/<condition>/<checkpoint>/*`: `episode_return`, `partial_episode_return`, `episodes`, `completed_episodes`, `raw_env_steps`, `policy_change`, `train/actor_loss_var`, `train/entropy`, `train/churn` | `online_exp2_pilot._emit` / `_run_branch` |
| `branch/training_returns/<checkpoint>` (image) and the `pilot_training_plot` row | `online_exp2_pilot._plot_training_curves` |
| `analysis.json` per-condition training-episode curves | `OnlineExp2._pilot_analysis` |

## Held-out diagnostics (primary W&B run; `official/raw_<step>/metrics.json` → `primary`)

These diagnostics port `replay_exp2_heldout.py` (exp2-heldout-v1). `<c>` is `small` or `large`.

| Key | Meaning |
|---|---|
| `heldout/gradient_cosine`, `heldout/update_cosine` | Cosine between the small and large actor gradients and between their one-step parameter updates |
| `heldout/<c>_train_td_mse`, `heldout/<c>_test_td_mse` | Mean squared TD residual on 256 replay samples and on 256 held-out samples |
| `heldout/<c>_gradient_norm`, `heldout/<c>_delta_norm` | Actor gradient norm and actor update norm |
| `heldout/<c>_reward_return_mse_complete` | MSE between the critic's Q prediction and the discounted reward-to-go, on held-out transitions from episodes that ended by termination. As in the pilot, the key is omitted when no held-out episode terminated. DMC and Myo rarely terminate, so this key will often be missing. |
| `heldout/checkpoint_raw_steps` | Step axis |

## Per-checkpoint arrays (`official/raw_<step>/diagnostics.npz`, pilot format)

The file holds:

- `indices` and `train_indices`
- `reward_to_go` and `complete`
- `prediction_<c>`, for the full held-out set
- `<c>_train_td_residual` and `<c>_heldout_td_residual` (256 each)
- `<c>_gradient` and `<c>_parameter_delta` (flattened actor pytrees)
- `mc_return` (G_t), `mc_nmse_<c>` and `mc_bootstrap` (the reference bootstrap value at every next state; only cut-off entries are used)
- `dataset_sha256`, `checkpoint`, `checkpoint_identity` (the actor SHA-256) and `metrics_json`

The held-out trajectory is `official/raw_<step>/heldout.npz` (5,000 raw steps).

## Supplementary overfitting run (separate W&B project)

| Key | Meaning |
|---|---|
| `supplementary/<own or common>/<c>/td_D`, `td_V`, `td_H` | Mean squared TD error on equal-sized batches from training replay D, validation buffer V and held-out H |
| `supplementary/<own or common>/<c>/gap1`, `gap2` | `td_V/td_D` and `td_H/td_V` |
| `supplementary/mc/<c>/mse` | Mean of (Q_c(s_t, a_t) - G_t)^2 over every transition in H. G_t is the discounted return inside each episode of H. A truncated episode, or the end of the 5,000-raw-step rollout, adds gamma times the reference bootstrap: the reference target critic at the next state, with an action sampled from the reference actor, minus temperature times its log-probability. A terminated episode adds 0. The discount is the same gamma per agent step (n_step=1) as `td_residuals`. Owner-approved secondary metric (MC-return value error; Ilyas et al. 2018, arXiv 1811.02553; Fujimoto et al. 2022, arXiv 2201.12417; Garbers 2026, arXiv 2607.00452). |
| `supplementary/mc/<c>/nmse` | `mse / var(G)`, a scale-free version. When G is (near-)constant it is undefined: it is logged as NaN with a warning (NaN in W&B, `metrics.json` and `diagnostics.npz` as `mc_nmse_<c>`, null in `online_exp2.jsonl`), and the run continues. `mse` is still checked for finiteness. |
| `supplementary/batch_size`, `supplementary/checkpoint_raw_steps` | Batch size and step axis |

W&B logging happens only when a checkpoint's diagnostics are computed for the first time. A resumed checkpoint reads `metrics.json` and logs nothing again.

`heldout/<c>_reward_return_mse_complete` is kept. It averages only over transitions from terminated episodes, with no bootstrap. The MC metric averages over all of H, so the old value is not a strict subset of the logged MC values.

## Intentionally not ported

- **Exp1 plasticity probes and the pilot frozen-branch probes.** The official protocol disables probes: `_probe` does nothing, `probe_checkpoints` is `[]`, and the only conditions are `small_learning` and `large_learning`.
- **The pilot's per-checkpoint `heldout_reference.npz` dataset.** It is replaced by a fresh held-out trajectory at each checkpoint.
- **Actor-intervention `loss` and `entropy`.** These values exist in the intervention records but were not logged in the pilot either.

## Resuming under a different commit (reruns only)

A saved run normally resumes only under the commit that wrote it. `OnlineExp2.restore` compares `source_commit` and `source_sha256`. To rerun a run that halted on a non-finite Monte Carlo `nmse` with the fixed code, set:

```
EXP2_ALLOW_SOURCE_MISMATCH_RESUME=<saved run's full source_commit SHA>
```

The resume is allowed only when all of the following hold:

- The protocol is `exp2-official-v1`.
- The variable equals the saved commit exactly.
- The config hash and payload hash match.
- All later identity, W&B-id, held-out and state checks pass.

Without the variable, the strict check is unchanged.

An allowed resume is recorded in three places:

- `source_history.json` in the run directory. The first entry is the original source; each resume appends the running source and the raw-step checkpoint it resumed from.
- A `source_mismatch_resume` row in `online_exp2.jsonl`.
- `source_commits` in the W&B config and summary of the same primary run.

The rerun continues from the last saved checkpoint under the same W&B run id. A test checks that the reference, shadow and V state at the next checkpoint equal those of an uninterrupted run. The halted checkpoint's diagnostics were never written, so they are computed once, after the resume. A run that halted inside a branch has a `diagnostics/raw_<step>/progress.pkl` bound to the old source. That case is not covered: it still fails the branch identity check.
