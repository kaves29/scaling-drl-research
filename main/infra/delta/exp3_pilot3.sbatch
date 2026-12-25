#!/bin/bash
#SBATCH --job-name=echocritic-exp3-pilot3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=02:00:00
# One stage for the listed parents, several at a time on one GPU. Finished parents
# are skipped, so the same command resumes a killed job.
set -euo pipefail
if [[ $# != 9 ]]; then
    echo "Usage: sbatch [site flags] exp3_pilot3.sbatch REPO PYTHON EXP2_RESULTS RESULTS SOURCE_SHA EXP2_SHA STAGE PER_GPU \"PARENT ...\"" >&2
    echo "PARENT is an Exp2 run directory name, e.g. dog-run_seed3_reference_small" >&2
    exit 2
fi
repo=$1 python=$2 exp2=$3 results=$4 source_sha=$5 exp2_sha=$6 stage=$7 per_gpu=$8 parents=$9
cd "$repo/main"
if [[ "$(git rev-parse HEAD)" != "$source_sha" ]] || ! git diff --quiet HEAD --; then
    echo "Unexpected or dirty source checkout" >&2
    exit 2
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# The rollout policy runs on the CPU, single-threaded so that rounding is fixed.
export JAX_PLATFORMS=cuda,cpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
export EXP12_JAX_CACHE_DIR="$results/jax_cache"
workers=$((${SLURM_CPUS_PER_TASK:-16} / per_gpu))
mkdir -p "$results/logs"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 5 \
    > "$results/logs/gpu_${SLURM_JOB_ID:-local}.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
run_parent() {
    mkdir -p "$results/parents/$1"
    flock -n "$results/parents/$1/.lock" /usr/bin/time -v \
        "$python" -B -m experiments.exp12.exp3_pilot3_tests --stage "$stage" \
        --run-dir "$exp2/$1" --exp2-commit "$exp2_sha" --results "$results/parents" \
        --workers "$workers" >> "$results/logs/$1_$stage.log" 2>&1 ||
        { echo "FAILED $1 $stage" >&2; return 1; }
    echo "DONE $1 $stage"
}
export -f run_parent
export python exp2 exp2_sha results stage workers
tr ' ' '\n' <<< "$parents" | grep . | xargs -P "$per_gpu" -I{} bash -c 'run_parent {}'
