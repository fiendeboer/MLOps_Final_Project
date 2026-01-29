#!/bin/bash
#SBATCH --job-name=mlp_train
#SBATCH --partition=gpu_course
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --output=train_%j.out
#SBATCH --error=train_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --array=0

module load 2025
module load Python/3.13.1-GCCcore-14.2.0
module load matplotlib/3.10.3-gfbf-2025a
module load CUDA/12.8.0
module purge

echo "=== Job started at $(date) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU: $CUDA_VISIBLE_DEVICES"

source ~/test_venv/bin/activate

PROJECT_ROOT=$(git rev-parse --show-toplevel)
cd "$PROJECT_ROOT" || exit 1
export MLFLOW_TRACKING_URI="file://${PROJECT_ROOT}/mlruns"

export PYTHONPATH=""

python scripts/train_nlp.py