#!/bin/bash
#SBATCH --job-name=pcam_train
#SBATCH --output=slurm_train_%j.out
#SBATCH --error=slurm_train_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=gpu_course
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB

echo "=== Job started at: $(date) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_JOB_NODELIST"

# Load modules
module load 2025
module load Python/3.13.1-GCCcore-14.2.0
module load CUDA/12.8.0

# Activate virtual environment
source ~/venvs/pytorch_gpu_env/bin/activate

# Navigate to project directory
cd ~/MLOps_2026

# Run training
echo "Starting training..."
python scripts/train.py --config configs/train_config.json

echo "=== Job completed at: $(date) ==="
