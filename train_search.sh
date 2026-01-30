#!/bin/bash
#SBATCH --job-name=mlp_grid_search
#SBATCH --partition=gpu_course
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=grid_search_%j.out
#SBATCH --error=grid_search_%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

# Load modules
module load 2025
module load Python/3.13.1-GCCcore-14.2.0
module load matplotlib/3.10.3-gfbf-2025a
module load CUDA/12.8.0

echo "=== Job started at $(date) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU: $CUDA_VISIBLE_DEVICES"

# Activate virtual environment
source ~/test_venv/bin/activate  # Update virtual environment path as required
echo "Python: $(python --version)"
echo "PyTorch: $(python -c "import torch; print(torch.__version__)")"

# Navigate to Git repository root
PROJECT_ROOT=$(git rev-parse --show-toplevel)
cd "$PROJECT_ROOT" || { echo "Failed to navigate to Git root."; exit 1; }
echo "Project root: $PROJECT_ROOT"

# Use local mlruns folder as MLflow backend
export MLFLOW_TRACKING_URI="file://${PROJECT_ROOT}/mlruns"
echo "MLFLOW_TRACKING_URI set to: $MLFLOW_TRACKING_URI"

echo "Starting grid search training..."
# Run the grid search script
python scripts/grid_search_train.py --config configs/config.yaml

echo "=== Job completed at $(date) ==="