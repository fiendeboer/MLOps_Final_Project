#!/bin/bash
#SBATCH --job-name=mlops_test_job
#SBATCH --output=slurm_output_%j.txt
#SBATCH --error=slurm_error_%j.txt
#SBATCH --time=00:05:00
#SBATCH --partition=thin_course
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1GB

echo "=== SLURM JOB STARTED ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_JOB_NODELIST"
echo "Submit time: $(date)"

# Load modules
module load 2025
module load Python/3.13.1-GCCcore-14.2.0

# Activate virtual environment
source ~/venvs/pytorch_gpu_env/bin/activate

# Run the Python script
python slurm.py

echo "=== SLURM JOB COMPLETED ==="
echo "Completion time: $(date)"

