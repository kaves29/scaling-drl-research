#!/usr/bin/env bash
# One GPU pod of a study queue. STUDIES="exp1_obs oracle_obs"; the job files are built once, by whichever pod is first.
set -euo pipefail
source scripts/app/nrp/bootstrap.sh app
export XLA_PYTHON_CLIENT_PREALLOCATE=false EXP12_JAX_CACHE_ROOT=/data/app-study/jax_cache
export WARP_CACHE_PATH="/data/app-study/warp_cache/$JOB_COMPLETION_INDEX" WANDB_DIR=/data/app-study/wandb
mkdir -p "$WANDB_DIR" /data/app-study/jobs
bash scripts/app/preflight.sh
source scripts/app/nrp/packing.sh
FILES=()
exec 9> /data/app-study/jobs/build.lock; flock 9
for study in $STUDIES; do
  file=/data/app-study/jobs/$study.jsonl
  # Built once and never again: another grouping of seeds while runs are going would start them a second time.
  [ -s "$file" ] || "$PYTHON" scripts/app/manifest.py build --study "$study" --out "$file" \
    --overrides assets_root=/data/app-study/assets --overrides results_root=/data/app-study/results
  FILES+=("$file")
done
flock -u 9
echo "[run] processes per GPU: $CRITIC_WORKERS"
"$PYTHON" scripts/app/manifest.py run --jobs "${FILES[@]}" --critic-workers $CRITIC_WORKERS
