#!/usr/bin/env bash
# One GPU: preflight, then seeds per process, then processes per GPU. Writes /data/app-study/bench.jsonl.
set -euo pipefail
source scripts/app/nrp/bootstrap.sh app
export XLA_PYTHON_CLIENT_PREALLOCATE=false EXP12_JAX_CACHE_ROOT=/data/app-study/jax_cache
bash scripts/app/preflight.sh
OUT=/data/app-study/bench.jsonl; : > $OUT
one() {  # critic, seeds -> one JSON line; a failure (out of memory, timeout) gives none
  timeout -k 30 3600 "$PYTHON" -W ignore scripts/app/benchmark.py --critic "$1" --seeds "$2" --steps 100 \
    --overrides assets_root=/data/app-study/assets 2>/tmp/bench.err | grep '^{' || { tail -3 /tmp/bench.err >&2; true; }
}
for critic in D2W512 D4W1024 D4W1536; do
  for k in 1 2 5 10; do
    line="$(one $critic $k)"; [ -n "$line" ] || break
    echo "$line" | tee -a $OUT
  done
done
K="$($PYTHON scripts/app/nrp/choose.py best-k $OUT)"; echo "[bench] seeds per process: $K"
for critic in D2W512 D4W1536; do
  k="$(tr ' ' '\n' <<< "$K" | sed -n "s/^$critic=//p")"
  for w in 2 4 6; do
    for i in $(seq $w); do one $critic $k > /tmp/w$i.json & done; wait
    [ "$(cat /tmp/w*.json | wc -l)" -eq "$w" ] || { rm -f /tmp/w*.json; break; }  # they did not all fit
    cat /tmp/w*.json | sed "s/^{/{\"workers\": $w, /" | tee -a $OUT; rm -f /tmp/w*.json
  done
done
echo "$K" > /data/app-study/seeds_per_process.txt
echo "[bench] OK"
