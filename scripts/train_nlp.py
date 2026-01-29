#!/usr/bin/env python3
import os
import sys
from pathlib import Path
import numpy
if not hasattr(numpy, "_core"):
    sys.modules['numpy._core'] = numpy
    sys.modules['numpy._core.multiarray'] = numpy.core.multiarray
    sys.modules['numpy._core.numeric'] = numpy.core.numeric
    sys.modules['numpy._core.defchararray'] = numpy.core.defchararray
import torch
import yaml
import sys
import pickle

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_core.models.mlp import MLP
from src.ml_core.solver.trainer import Trainer
from src.ml_core.data.loader import get_dataloaders
from src.ml_core.utils.logging import seed_everything
from src.ml_core.utils.tracker import ExperimentTracker
from scripts.tSNE import get_tsne_visualization

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    seed_everything(config.get("data", {}).get("random_seed", 42))

    tracker = ExperimentTracker(
        experiment_name="tcga_multimodal_fusion",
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

    #get_tsne_visualization(model, val_loader, config, device)
    #un-comment to create tSNE graph, we made it a comment, because
    #we do not want to generate the graph every single time we run
    #our training process. :)

if __name__ == "__main__":
    main()