#!/bin/bash
# Application study on Delta: one Slurm array task = one GPU = one shard of a job file.
# NOT submitted by anyone yet; the owner approves every submission. Submit from <checkout>/main:
#   mkdir -p logs
#   APP_ENV=/abs/env JOBS=/abs/jobs/exp1_obs.jsonl WORKERS=1 sbatch --array=0-44 scripts/app/delta_job.sbatch
# A task that hits the time limit resumes when the same array index is submitted again.
#SBATCH --job-name=app_study
#SBATCH --account=biqc-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
# Checked on one running job: gpuA100x4-type nodes (A100-SXM4-40GB) had driver 595.112.13. Other Delta GPU
# partitions were not checked; run the full preflight there first.
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?submit with sbatch from main/}"
: "${APP_ENV:?set APP_ENV to the application environment}" "${JOBS:?set JOBS to a file made by manifest.py build}"
export PYTHON="$APP_ENV/bin/python" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 XLA_PYTHON_CLIENT_PREALLOCATE=false
bash scripts/app/preflight.sh --quick
"$PYTHON" scripts/app/manifest.py run --jobs $JOBS --workers "${WORKERS:-1}" \
  --shard "$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT"   # own part of the list: file locks between nodes are unchecked here
