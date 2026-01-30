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

# Install dependencies
pip install .
```

## 1. Training Reproduction
To reproduce the champion model, simply submit the provided SLURM script to the Snellius cluster. The default parameters in configs/config.yaml are pre-configured to the optimal settings discovered during our experimentation.
```
sbatch train.sh
```
_If you wish to explore different hyperparameters, you can modify configs/config.yaml or pass arguments directly to the training script. Note that changing these can affect the throughput achieved by the current  configuration._

## 2. Inference & Evaluation
The training process automatically identifies and saves the best-performing weights to experiments/results/checkpoints/best_model.pt. To run inference on the test set using the best model, use the following command (after running at least 1 training):
```
python scripts/inference.py #This defaults to patient 87 in our test set.
```
To run it on a specific patient id, use:
```
python scripts/inference.py --id <patient_id>
```
To run it on a file that is not our test set, use:
```
python scripts/inference.py --file <other_file_path.pkl> #This defaults to the first patient in the file.
```
To run it on another file, using a specific patient id, use:
```
python scripts/inference.py --file <other_file_path.pkl> --id <patient_id>
```
## 3. Experiment Tracking (MLflow and Tensorboard)
We use MLflow and Tensorboard to monitor training stability and system throughput in real-time. Use these commands to open the environments:

```
mlflow ui
tensorboard --logdir experiments/results
```
---
## 4. Cancer conversions (for simplicity)
We converted cancer types to numbers for simplicity. When reading our graphs, refer to this dictionary.
```
ID    | Cancer Type Name
-------------------------
0     | ACC            
1     | BLCA           
2     | BRCA           
3     | CESC           
4     | CHOL           
5     | COAD           
6     | DLBC           
7     | ESCA           
8     | GBM            
9     | HNSC           
10    | KICH           
11    | KIRC           
12    | KIRP           
13    | LAML           
14    | LGG            
15    | LIHC           
16    | LUAD           
17    | LUSC           
18    | MESO           
19    | OV             
20    | PAAD           
21    | PCPG           
22    | PRAD           
23    | READ           
24    | SARC           
25    | SKCM           
26    | STAD           
27    | TGCT           
28    | THCA           
29    | THYM           
30    | UCEC           
31    | UCS            
32    | UVM
```
## 5. Project Structure
Our project is structured in a clear and transparent manner as to keep it as overseeable as possible.

```
.
├── scripts/              # The scripts used to run the model and various plots
│   ├── inference.py      # Script used to run checkpoints
│   └── train_nlp.py      # Entry point for training
├── data/                 # All data needed to run the training
│   ├── tcga_data/        # TCGA dataset (including embeddings)
│   └── vllm/             # Scripts and Jobs for decoding and encoding text data with vLLM
├── configs/              # YAML files for hyperparameters
├── mlruns/               # Folder opened by mlflow ui to record all data
├── src/ml_core/          # The Source Code (Library)
│   ├── data/             # Data loaders and transformations
│   ├── models/           # PyTorch model architectures
│   ├── solver/           # Trainer class and loops
│   └── utils/            # Loggers and experiment trackers
├── experiments/          # The Laboratory
│   └── results/          # Checkpoints and logs (Auto-generated)
├── tests/                # Unit tests
├── train.sh              # Job sent to Snellius to run the model training
└── pyproject.toml        # Config for Tools (Ruff, Pytest)
```
