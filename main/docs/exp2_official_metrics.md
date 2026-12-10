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
- `dataset_sha256`, `checkpoint`, `checkpoint_identity` (the actor SHA-256) and `metrics_json`

The held-out trajectory is `official/raw_<step>/heldout.npz` (5,000 raw steps).

## Supplementary overfitting run (separate W&B project)

| Key | Meaning |
|---|---|
| `supplementary/<own or common>/<c>/td_D`, `td_V`, `td_H` | Mean squared TD error on equal-sized batches from training replay D, validation buffer V and held-out H |
| `supplementary/<own or common>/<c>/gap1`, `gap2` | `td_V/td_D` and `td_H/td_V` |
| `supplementary/batch_size`, `supplementary/checkpoint_raw_steps` | Batch size and step axis |

W&B logging happens only when a checkpoint's diagnostics are computed for the first time. A resumed checkpoint reads `metrics.json` and logs nothing again.

## Intentionally not ported

- **Exp1 plasticity probes and the pilot frozen-branch probes.** The official protocol disables probes: `_probe` does nothing, `probe_checkpoints` is `[]`, and the only conditions are `small_learning` and `large_learning`.
- **The pilot's per-checkpoint `heldout_reference.npz` dataset.** It is replaced by a fresh held-out trajectory at each checkpoint.
- **Actor-intervention `loss` and `entropy`.** These values exist in the intervention records but were not logged in the pilot either.
