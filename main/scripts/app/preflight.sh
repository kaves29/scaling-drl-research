#!/usr/bin/env bash
# Run first on every kind of GPU node, inside the job's own container and Python environment:
#     bash scripts/app/preflight.sh
# Exits non-zero, with the reason, if this node cannot run the application study. Takes about 2 minutes
# after the first compile. It trains nothing that is kept and does not use W&B.
#     bash scripts/app/preflight.sh --quick      only the glibc, driver and library checks (start of every job)
set -euo pipefail
cd "$(dirname "$0")/../.."
MIN_DRIVER=580.178.04  # tested: simulator + learner ran on a T4 with this driver (Isaac Lab documents 595.58.03 for CUDA 13)
MIN_GLIBC=2.34         # an Isaac Lab dependency (ovstorage) ships only manylinux_2_34 wheels
PYTHON="${PYTHON:-python}"

fail() { echo "[preflight] FAIL: $*" >&2; exit 1; }
at_least() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -n1)" = "$2" ]; }

glibc="$(getconf GNU_LIBC_VERSION | awk '{print $2}')"
at_least "$glibc" "$MIN_GLIBC" || fail "glibc $glibc is older than $MIN_GLIBC; use a newer container image"

command -v nvidia-smi >/dev/null || fail "nvidia-smi not found: no NVIDIA GPU on this node"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
drivers="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[ -n "$drivers" ] || fail "nvidia-smi lists no GPU"
while read -r driver; do
  at_least "$driver" "$MIN_DRIVER" || fail "NVIDIA driver $driver is older than $MIN_DRIVER"
done <<< "$drivers"

"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), "Python 3.12 is needed"'
"$PYTHON" - <<'PY' || fail "JAX or torch does not see the GPU"
import jax, torch
assert jax.default_backend() == "gpu", f"JAX backend is {jax.default_backend()}"
assert torch.cuda.is_available(), "torch.cuda is not available"
print("[preflight] jax", jax.__version__, jax.devices(), "torch", torch.__version__, "CUDA", torch.version.cuda)
PY

if [ "${1:-}" != "--quick" ]; then
"$PYTHON" scripts/app/benchmark.py --seeds 1 --critic D2W512 --steps 200 --synthetic \
  || fail "the simulator + learner smoke test did not finish"
fi
echo "[preflight] OK: glibc $glibc, driver $(echo $drivers)"
