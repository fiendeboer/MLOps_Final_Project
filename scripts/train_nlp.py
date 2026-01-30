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
from collections import Counter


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

    with open('data/tcga_data/tcga_patient_to_cancer_type.pkl', 'rb') as f:
        patient_to_label = pickle.load(f)

    counts_dict = Counter(patient_to_label.values())

    counts = torch.tensor([counts_dict.get(i, 0) for i in range(33)], dtype=torch.float)

    weights = 1.0 / (counts + 1e-8)

    weights[counts == 0] = 0.0

    active_classes = (counts > 0).sum()
    weights = (weights / weights.sum()) * active_classes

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
        tracker=tracker,
        weights=weights
    )

    trainer.fit(train_loader, val_loader)

    #get_tsne_visualization(model, val_loader, config, device)
    #un-comment to create tSNE graph, we made it a comment, because
    #we do not want to generate the graph every single time we run
    #our training process. :)

if __name__ == "__main__":
    main()