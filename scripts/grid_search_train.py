#!/usr/bin/env python3
import os
import sys
from pathlib import Path
import numpy
import copy
import itertools
import yaml
import torch

# Fix for numpy compatibility issues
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
    """
    Helper to update specific config keys that might be nested 
    under 'model' or 'training'.
    """
    if param_name in ['hidden_units', 'dropout_rate']:
        config['model'][param_name] = param_value
    elif param_name in ['batch_size', 'learning_rate']:
        config['training'][param_name] = param_value
    else:
        # Fallback or error if you add other params later
        print(f"Warning: Don't know where to place {param_name} in config. Ignoring.")

def run_single_experiment(config, run_name_suffix):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    seed_everything(config.get("data", {}).get("random_seed", 42))

    # Append parameters to experiment name for clarity in MLflow
    experiment_name = f"tcga_grid_search_{run_name_suffix}"
    
    print(f"\n{'='*50}")
    print(f"Starting Run: {experiment_name}")
    print(f"Parameters: LR={config['training']['learning_rate']}, "
          f"BS={config['training']['batch_size']}, "
          f"Drop={config['model']['dropout_rate']}, "
          f"Units={config['model']['hidden_units']}")
    print(f"{'='*50}\n")

    tracker = ExperimentTracker(
        experiment_name="tcga_multimodal_fusion_grid",
        config=config,
    )

    train_loader, val_loader = get_dataloaders(config)

    model = MLP(config).to(device)
    
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        config=config,
        device=device,
        tracker=tracker
    )

    trainer.fit(train_loader, val_loader)

def main():
    base_config = load_config()
    search_space = base_config.get('search_space', {})

    if not search_space:
        print("No 'search_space' found in config. Running single training.")
        run_single_experiment(base_config, "default")
        return

    # Extract keys and values for Cartesian product
    keys, values = zip(*search_space.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    print(f"Found {len(combinations)} combinations to test.")

    for i, params in enumerate(combinations):
        # Deep copy to ensure fresh config for every run
        current_config = copy.deepcopy(base_config)
        
        # Construct a suffix for the run name
        run_suffix_parts = []
        
        for key, value in params.items():
            update_nested_config(current_config, key, value)
            # Create a short string for the run name (e.g., lr_0.001)
            short_key = key.replace("learning_rate", "lr").replace("batch_size", "bs").replace("dropout_rate", "drop").replace("hidden_units", "arch")
            run_suffix_parts.append(f"{short_key}_{str(value)}")
        
        run_name_suffix = "-".join(run_suffix_parts)
        
        print(f"Running experiment {i+1}/{len(combinations)}")
        run_single_experiment(current_config, run_name_suffix)

if __name__ == "__main__":
    main()