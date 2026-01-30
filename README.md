# TCGA Multimodal Cancer Classification (MLOps)

This repository contains an end-to-end MLOps pipeline for classifying 33 types of cancer using the TCGA dataset. The architecture utilizes a Multimodal Fusion MLP that combines Visual (1024-dim) and Textual (768-dim) embeddings. The project features automated experiment tracking via MLflow and Tensorboard, a ReduceLROnPlateau scheduler for numerical stability and comprehensive bottleneck analysis on the Snellius HPC.

### Installation
```
# Clone the repository
git clone https://github.com/scur2272/MLOps_Final_Project.git
cd MLOps_Final_Project

# Setup environment
python -m venv venv_mlops
source venv_mlops/bin/activate

# Install dependencies (Standard MLOps stack)
pip install -r requirements.txt
or
pip install .
```

## 1. Training Reproduction
To reproduce the champion model, simply submit the provided SLURM script to the Snellius cluster. The default parameters in configs/config.yaml are pre-configured to the optimal settings discovered during our experimentation.
```
sbatch train.sh
```
_If you wish to explore different hyperparameters, you can modify configs/config.yaml or pass arguments directly to the training script. Note that changing these can affect the throughput achieved by the current  configuration._

## 2. Inference & Evaluation
The training process automatically identifies and saves the best-performing weights to experiments/results/checkpoints/best_model.pt. To run inference on the test set using one random patient ID using the best model, use the following command (after running at least 1 training):
```
python scripts/inference.py
```
## 3. Experiment Tracking (MLflow and Tensorboard)
We use MLflow and Tensorboard to monitor training stability and system throughput in real-time. Use these commands to open the environments:

```
mlflow ui
tensorboard --logdir experiments/results
```
---
