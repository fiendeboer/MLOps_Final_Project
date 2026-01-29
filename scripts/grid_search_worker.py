#!/usr/bin/env python3
import os
import sys
import argparse
from pathlib import Path
import numpy
import copy
import itertools
import yaml
import torch
import pickle
import mlflow
from collections import Counter

# Fix for numpy compatibility
if not hasattr(numpy, "_core"):
    sys.modules['numpy._core'] = numpy
    sys.modules['numpy._core.multiarray'] = numpy.core.multiarray
    sys.modules['numpy._core.numeric'] = numpy.core.numeric
    sys.modules['numpy._core.defchararray'] = numpy.core.defchararray

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_core.models.mlp import MLP
from src.ml_core.solver.trainer import Trainer
from src.ml_core.data.loader import get_dataloaders
from src.ml_core.utils.logging import seed_everything
from src.ml_core.utils.tracker import ExperimentTracker

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def update_nested_config(config, param_name, param_value):
    if param_name in ['hidden_units', 'dropout_rate']:
        config['model'][param_name] = param_value
    elif param_name in ['batch_size', 'learning_rate']:
        config['training'][param_name] = param_value

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job_index", type=int, required=True, help="Index of the grid search combination to run")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    base_config = load_config(args.config)
    search_space = base_config.get('search_space', {})

    if not search_space:
        print("No search space found.")
        sys.exit(1)

    # 1. Generate all combinations deterministically
    # We sort keys to ensure index 5 is always the same combination
    keys = sorted(search_space.keys()) 
    values = [search_space[k] for k in keys]
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    # 2. Pick the specific combination for this job index
    if args.job_index < 0 or args.job_index >= len(combinations):
        print(f"Index {args.job_index} out of bounds. Total combinations: {len(combinations)}")
        sys.exit(1)

    params = combinations[args.job_index]
    
    # 3. Create run name and update config
    current_config = copy.deepcopy(base_config)
    run_suffix_parts = []
    
    for key, value in params.items():
        update_nested_config(current_config, key, value)
        short_key = key.replace("learning_rate", "lr").replace("batch_size", "bs").replace("dropout_rate", "drop").replace("hidden_units", "arch")
        run_suffix_parts.append(f"{short_key}_{str(value)}")
    
    run_name = "grid_" + "-".join(run_suffix_parts)
    
    # 4. Run the Training
    print(f"=== Worker {args.job_index} processing: {run_name} ===")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_everything(current_config.get("data", {}).get("random_seed", 42))
    
    with open('data/tcga_data/tcga_patient_to_cancer_type.pkl', 'rb') as f:
        patient_to_label = pickle.load(f)

    counts_dict = Counter(patient_to_label.values())

    counts = torch.tensor([counts_dict.get(i, 0) for i in range(33)], dtype=torch.float)

    weights = 1.0 / (counts + 1e-8)

    weights[counts == 0] = 0.0

    active_classes = (counts > 0).sum()
    weights = (weights / weights.sum()) * active_classes


    try:
        tracker = ExperimentTracker(
            experiment_name="tcga_multimodal_fusion_grid",
            config=current_config,
        )

        train_loader, val_loader = get_dataloaders(current_config)
        model = MLP(current_config).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=current_config["training"]["learning_rate"],
            weight_decay=current_config["training"]["weight_decay"],
        )

        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            config=current_config,
            device=device,
            tracker=tracker
        )

        trainer.fit(train_loader, val_loader)

    except Exception as e:
        print(f"Error in job {args.job_index}: {e}")
        raise e
    finally:
        if mlflow.active_run():
            mlflow.end_run()

if __name__ == "__main__":
    main()