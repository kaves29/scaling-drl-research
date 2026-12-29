#!/usr/bin/env bash
# End-to-end check with toy settings (CPU or GPU, W&B offline, development seeds; about 20 minutes on one CPU):
# layouts -> radio maps -> training of all four information types -> Pilot 2 -> Pilot 3 -> Pilot 1 -> tables, plots.
#     PYTHON=<application env python> RADIO_PYTHON=<radio env python> bash scripts/app/smoke.sh /abs/empty/dir
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:?usage: smoke.sh /absolute/output/dir}"
PYTHON="${PYTHON:-python}"
export WANDB_MODE=offline WANDB_DIR="$OUT/wandb"
mkdir -p "$WANDB_DIR"

ROOTS=(--overrides "assets_root=$OUT/assets" --overrides "results_root=$OUT/results")
LAYOUTS=(--overrides layouts.train=4 --overrides layouts.heldout=2)
TOY=(run_role=dev 'seeds=[101,102]' critic_num_blocks=1 actor_hidden_dim=8 env.num_train_envs=4 evaluation_rovers=6 num_env_steps=800
     logging_per_interaction_step=80 evaluation_per_interaction_step=80 num_eval_episodes=6
     checks.train_layout_episodes=4 checks.heldout_steps=30 checks.td_batch=32 checks.probe_pool=64 checkpoint.every=400
     buffer.min_length=40 buffer.sample_batch_size=8 diagnostics.kl_reference_size=8 task.max_steps=30
     probe.rounds=2 probe.steps=5 probe.pool_size=64 probe.batch_size=8 probe.eval_chunk=32 trigger.resamples=50)
TOY_ARGS=(); for x in "${TOY[@]}"; do TOY_ARGS+=(--overrides "$x"); done

"$PYTHON" scripts/app/build_assets.py --part layouts --env e1_open "${ROOTS[@]}" "${LAYOUTS[@]}"
"${RADIO_PYTHON:-$PYTHON}" scripts/app/build_assets.py --part radio --env e1_open "${ROOTS[@]}" "${LAYOUTS[@]}"

app() {  # experiment, config, overrides...
  local experiment="$1" config="$2"; shift 2
  local extra=(); for x in "$@"; do extra+=(--overrides "$x"); done
  echo "[smoke] $experiment $config $*"
  "$PYTHON" run.py --experiment "$experiment" --config_name "$config" "${ROOTS[@]}" "${LAYOUTS[@]}" "${TOY_ARGS[@]}" "${extra[@]}"
}
for info in symmetric privileged_obs privileged_history_obs oracle_obs; do app app_train app/exp1 "info=$info" critic_hidden_dim=16; done
app app_train app/pilot2 history=1 critic_hidden_dim=16
for info in symmetric privileged_obs; do
  app app_swap app/pilot3 "info=$info" critic_hidden_dim=32 num_env_steps=400 swap.source_critic=D1W16 swap.fit_updates=20
done
app app_ledger app/pilot1 'ledger.critics=[D1W16]'
"$PYTHON" -m application.analysis --results-root "$OUT/results" --out "$OUT/analysis" --seeds 101 102 --pilot-seeds 101 102 --reps 200
for f in exp1_scaling.png pilot1_knowledge.png pilot2_aliasing.png pilot3_swap.png exp1_gap_closed.csv; do
  test -s "$OUT/analysis/$f" || { echo "[smoke] FAIL: $f is missing" >&2; exit 1; }
done
echo "[smoke] OK: $OUT"
