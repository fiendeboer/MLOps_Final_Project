#!/bin/bash
#SBATCH --job-name=pcam_train
#SBATCH --output=slurm_logs/train_%j.out
#SBATCH --error=slurm_logs/train_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=gpu_course
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB

echo "========================================"
echo "SLURM Job Started"
echo "========================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Job Name:  $SLURM_JOB_NAME"
echo "Node:      $SLURM_JOB_NODELIST"
echo "GPU:       $SLURM_JOB_GPUS"
echo "Start:     $(date)"
echo "========================================"

# Load modules
module load 2025
module load Python/3.13.1-GCCcore-14.2.0
module load CUDA/12.8.0

# Check GPU
echo "=== GPU Information ==="
nvidia-smi
echo ""

# Activate virtual environment
echo "=== Activating Environment ==="
source ~/venvs/pytorch_gpu_env/bin/activate

# Check PyTorch and CUDA
echo "=== PyTorch/CUDA Check ==="
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB')
"

# Create directories
echo "=== Creating Directories ==="
mkdir -p slurm_logs
mkdir -p experiments/simple_train

# Navigate to project
cd ~/MLOps_2026

# Run training
echo "========================================"
echo "Starting Training"
echo "========================================"
python train_pcam_simple.py

echo "========================================"
echo "SLURM Job Completed"
echo "========================================"
echo "End: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "========================================"
