#!/usr/bin/env bash
# CPU only: layouts and radio maps, once. Every run must use these files.
set -euo pipefail
source scripts/app/nrp/bootstrap.sh radio
export CUDA_VISIBLE_DEVICES="" DRJIT_LIBLLVM_PATH="$(ls /usr/lib/x86_64-linux-gnu/libLLVM*.so* | head -1)"
[ ! -e /data/app-study/assets/DONE ] || { echo "[assets] already built"; exit 0; }
for part in layouts radio; do
  py="$PYTHON"; [ $part = radio ] && py="$RADIO_PYTHON"
  "$py" scripts/app/build_assets.py --part $part --env all --overrides assets_root=/data/app-study/assets
done
touch /data/app-study/assets/DONE
