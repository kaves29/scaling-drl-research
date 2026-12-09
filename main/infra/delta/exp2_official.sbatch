#!/bin/bash
# Official Exp2 (exp2-official-v1) on Delta: 4 A100, 4 runs per GPU, 48 h slice.
# Do not submit without owner approval and a timing benchmark. Runs resume from
# their last checkpoint in the next slice; the queue keeps environment-block order.
#SBATCH --job-name=echocritic-exp2-official
#SBATCH --account=biqc-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --time=48:00:00
#SBATCH --output=echocritic-exp2-official-%j.out
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: sbatch exp2_official.sbatch REPO_ROOT PYTHON RESULTS BLOCKS" >&2
    exit 2
fi
repo_root=$1; python=$2; results=$3; blocks=$4
runs_per_gpu=4
cd "$repo_root/main"
export JAX_PLATFORMS=cuda,cpu MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
for gpu in 0 1 2 3; do
    for slot in $(seq 1 $runs_per_gpu); do
        CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$gpu "$python" -m experiments.exp12.official_exp2_queue \
            --results "$results" --blocks "$blocks" > "worker-$SLURM_JOB_ID-gpu$gpu-$slot.log" 2>&1 &
        sleep 30
    done
done
wait
