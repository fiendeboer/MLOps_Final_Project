#!/bin/bash
#SBATCH --job-name=mlp_grid
#SBATCH --partition=gpu_course
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/grid_%A_%a.out
#SBATCH --error=logs/grid_%A_%a.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --array=0-107%4


# ^^^ THE MAGIC LINE IS ABOVE: --array=0-107%4
# It means: Run jobs 0 to 107, but only run 4 concurrently.

# Create logs directory if it doesn't exist
mkdir -p logs

module load 2025
module load Python/3.13.1-GCCcore-14.2.0
module load matplotlib/3.10.3-gfbf-2025a
module load CUDA/12.8.0

source $HOME/MLOps_Final_Project/venv_mlops/bin/activate

PROJECT_ROOT=$(git rev-parse --show-toplevel)
cd "$PROJECT_ROOT" || exit 1
export MLFLOW_TRACKING_URI="file://${PROJECT_ROOT}/mlruns"

echo "=== Array Job ID: $SLURM_ARRAY_JOB_ID, Task ID: $SLURM_ARRAY_TASK_ID ==="

# Pass the SLURM_ARRAY_TASK_ID to the python script
python scripts/grid_search_worker.py --job_index $SLURM_ARRAY_TASK_ID --config configs/config.yaml