#!/usr/bin/env bash
# One GPU: preflight, then the planned processes per GPU for each critic size. Writes /data/app-study/bench.jsonl.
set -euo pipefail
source scripts/app/nrp/bootstrap.sh app
export XLA_PYTHON_CLIENT_PREALLOCATE=false EXP12_JAX_CACHE_ROOT=/data/app-study/jax_cache
bash scripts/app/preflight.sh
source scripts/app/nrp/packing.sh
OUT=/data/app-study/bench.jsonl; : > $OUT
# The planned packing, all at once: if one process runs out of memory, stop before any study is submitted.
for pair in $CRITIC_WORKERS; do
  critic="${pair%=*}"; w="${pair#*=}"; rm -f /tmp/w*.json
  for i in $(seq $w); do
    timeout -k 30 14400 "$PYTHON" -W ignore scripts/app/benchmark.py --critic "$critic" --seeds 1 --steps 50 \
      --overrides assets_root=/data/app-study/assets 2>/tmp/bench$i.err | grep '^{' > /tmp/w$i.json &
  done
  wait
  fit="$(cat /tmp/w*.json | wc -l)"
  [ "$fit" -eq "$w" ] || { tail -n 3 /tmp/bench*.err >&2; echo "[bench] FAIL: $fit of $w $critic processes finished"; exit 1; }
  cat /tmp/w*.json | sed "s/^{/{\"workers\": $w, /" | tee -a $OUT
done
echo "[bench] OK"
