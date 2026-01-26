#!/usr/bin/env python3


import os
import sys
from pathlib import Path
import mlflow
import torch
from torch.utils.data import DataLoader
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_core.models.mlp import MLP
from src.ml_core.solver.trainer import Trainer
from src.ml_core.data.loader import get_dataloaders
from src.ml_core.utils.logging import seed_everything

def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def main():
    config = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config["device"] = device
    seed_everything(config.get("data", {}).get("random_seed", 42))

    train_loader, val_loader = get_dataloaders(config)

    model = MLP(config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    tracker = ExperimentTracker(
        experiment_name="mlp_experiment",
        config=config,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        config=config,
        device=device,
        tracker=tracker,
    )

    tracker.log_model(model)

    results = trainer.fit(train_loader, val_loader)
    print(f"Training complete. Results in {tracker.get_run_dir()}")

    tracker.close()


if __name__ == "__main__":
    main()