#!/bin/bash
#SBATCH --job-name=echocritic-exp3-pilot3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --signal=B:TERM@60
# One of any number of jobs that share the tasks of one results directory
# (scripts/exp3_pilot3_pool.py; EXP3_POOL=scripts/exp3_pilot4_pool.py for Pilot 4). It ends as soon as it has nothing to do.
set -euo pipefail
if [[ $# -lt 8 ]]; then
    echo "Usage: sbatch [site flags] exp3_pilot3.sbatch REPO PYTHON EXP2_RESULTS RESULTS SOURCE_SHA EXP2_SHA --stage 1|2 [pool options]" >&2
    exit 2
fi
repo=$1 python=$2 exp2=$3 results=$4 source_sha=$5 exp2_sha=$6
shift 6
cd "$repo/main"
if [[ "$(git rev-parse HEAD)" != "$source_sha" ]] || ! git diff --quiet HEAD --; then
    echo "Unexpected or dirty source checkout" >&2
    exit 2
fi
mkdir -p "$results/logs"
export JAX_PLATFORMS=cpu
if nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null; then
    # The rollout policy runs on the CPU, the critics on the GPU.
    export JAX_PLATFORMS=cuda,cpu
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 \
        > "$results/logs/gpu_${SLURM_JOB_ID:-${POD_NAME:-local}}.csv" &
elif [[ ! " $* " =~ " --tests screen "(--|$) ]]; then
    echo "No GPU: only --tests screen may run here, everything else needs a GPU" >&2
    exit 2
fi
# Single-threaded so that the rounding of the rollout policy is fixed.
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
# Compiled CPU code must not travel between CPU models: mixed clusters set a local folder.
export EXP12_JAX_CACHE_DIR="${EXP12_JAX_CACHE_DIR:-$results/jax_cache}"
# exec: the pool itself receives the warning signal and frees its tasks.
exec "$python" -B "${EXP3_POOL:-scripts/exp3_pilot3_pool.py}" --exp2-results "$exp2" --results "$results" \
    --source-commit "$source_sha" --exp2-commit "$exp2_sha" "$@"
