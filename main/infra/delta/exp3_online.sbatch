#!/bin/bash
#SBATCH --job-name=echocritic-exp3-online
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@600
# One array element runs one task (or --pack N of them) of experiments/exp12/exp3_online_jobs.py.
# Resubmit the same array after a time limit or preemption: it resumes and skips finished work.
set -euo pipefail
if [[ $# -lt 5 ]]; then
    echo "Usage: sbatch [site flags] --array=0-23 exp3_online.sbatch REPO PYTHON RESULTS SOURCE_SHA train|exam-exp1|exam-new [options]" >&2
    exit 2
fi
repo=$1 python=$2 results=$3 source_sha=$4 mode=$5
shift 5
cd "$repo/main"
if [[ "$(git rev-parse HEAD)" != "$source_sha" ]] || ! git diff --quiet HEAD --; then
    echo "Unexpected or dirty source checkout" >&2
    exit 2
fi
mkdir -p "$results/logs"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=${WANDB_MODE:-offline}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export EXP12_JAX_CACHE_DIR="${EXP12_JAX_CACHE_DIR:-$results/jax_cache}"
index=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then index=(--index "$SLURM_ARRAY_TASK_ID"); fi
# exec: the runner itself receives the warning signal and lets training save its state.
exec "$python" -B -m experiments.exp12.exp3_online_jobs "$mode" --results "$results" "${index[@]}" "$@"
