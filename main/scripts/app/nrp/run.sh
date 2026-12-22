#!/usr/bin/env bash
# One GPU pod of a study queue. STUDIES="exp1 oracle"; the job files are built once, by whichever pod is first.
set -euo pipefail
source scripts/app/nrp/bootstrap.sh app
export XLA_PYTHON_CLIENT_PREALLOCATE=false EXP12_JAX_CACHE_ROOT=/data/app-study/jax_cache
export WARP_CACHE_PATH="/data/app-study/warp_cache/$JOB_COMPLETION_INDEX" WANDB_DIR=/data/app-study/wandb
mkdir -p "$WANDB_DIR" /data/app-study/jobs
bash scripts/app/preflight.sh
FILES=()
exec 9> /data/app-study/jobs/build.lock; flock 9
for study in $STUDIES; do
  file=/data/app-study/jobs/$study.jsonl
  # Built once and never again: another grouping of seeds while runs are going would start them a second time.
  [ -s "$file" ] || "$PYTHON" scripts/app/manifest.py build --study "$study" --out "$file" \
    --seeds-per-process $(cat /data/app-study/seeds_per_process.txt) \
    --overrides assets_root=/data/app-study/assets --overrides results_root=/data/app-study/results
  FILES+=("$file")
done
flock -u 9
GB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{print $1*1048576/1e9}')"
W="${WORKERS:-$("$PYTHON" scripts/app/nrp/choose.py workers /data/app-study/bench.jsonl "$GB")}"
echo "[run] $W processes on a $GB GB GPU"
"$PYTHON" scripts/app/manifest.py run --jobs "${FILES[@]}" --workers "$W"
