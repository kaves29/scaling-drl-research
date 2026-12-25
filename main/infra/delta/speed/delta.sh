#!/bin/bash
# Run inside an existing, owner-approved one-GPU allocation. No submission.
set -euo pipefail
: "${SLURM_JOB_ID:?}" "${CUDA_VISIBLE_DEVICES:?}" "${PHYSICAL_GPU_INDEX:?set allocated NVIDIA/DCGM index}"
: "${BASELINE:?}" "${CANDIDATE:?}" "${OUT:?}"
case "${MODE:-normal}" in
  normal) [[ -z "${CUDA_MPS_PIPE_DIRECTORY:-}" ]] || exit 2 ;;
  mps) : "${CUDA_MPS_PIPE_DIRECTORY:?use an administrator-approved existing MPS server}"
       echo get_server_list | nvidia-cuda-mps-control | grep -Eq '[0-9]' ;;
  *) exit 2 ;;
esac
unset EVENTS PYTHONPATH WANDB_API_KEY
exec python "$(dirname "$0")/bench.py" "$BASELINE" "$CANDIDATE" "$OUT" "$PHYSICAL_GPU_INDEX" "$@"
