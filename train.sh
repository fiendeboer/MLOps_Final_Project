#!/bin/bash
#SBATCH --job-name=mlp_train
#SBATCH --partition=gpu_course
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=train_%j.out
#SBATCH --error=train_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

module load 2025
module load Python/3.13.1-GCCcore-14.2.0
module load matplotlib/3.10.3-gfbf-2025a
module load CUDA/12.8.0

echo "=== Job started at $(date) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU: $CUDA_VISIBLE_DEVICES"

source venv_mlops/bin/activate
echo "Python: $(python --version)"
echo "PyTorch: $(python -c "import torch; print(torch.__version__)")"

PROJECT_ROOT=$(git rev-parse --show-toplevel)
cd "$PROJECT_ROOT" || { echo "Failed to navigate to Git root."; exit 1; }
echo "Project root: $PROJECT_ROOT"

export MLFLOW_TRACKING_URI="file://${PROJECT_ROOT}/mlruns"
echo "MLFLOW_TRACKING_URI set to: $MLFLOW_TRACKING_URI"

echo "Starting training..."
python scripts/train_nlp.py

echo "=== Job completed at $(date) ==="