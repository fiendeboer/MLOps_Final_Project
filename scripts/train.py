#!/usr/bin/env python3
"""
Training script for MLP model on PCAM dataset.
"""
import torch
import yaml
import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_core.models.mlp import MLP
from src.ml_core.solver.trainer import Trainer
from src.ml_core.data.loader import get_dataloaders
from src.ml_core.data.pcam import PCAMDataset

def load_config(config_path="configs/config.yaml"):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    # Load configuration
    config = load_config()
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Create data directory if it doesn't exist
    data_dir = config["data"]["data_dir"]
    os.makedirs(data_dir, exist_ok=True)
    
    # Get dataloaders
    print("Loading dataset...")
    train_loader, val_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=config["training"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        pin_memory=(device == "cuda")
    )
    
    # Initialize model
    print("Initializing model...")
    model = MLP(
        input_dim=config["model"]["input_dim"],
        hidden_dims=config["model"]["hidden_dims"],
        output_dim=config["model"]["output_dim"],
        dropout=config["model"]["dropout"]
    )
    
    # Initialize optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        config=config,
        device=device
    )
    
    # Train model
    print("\nStarting training...")
    results = trainer.fit(train_loader, val_loader)
    
    # Print final results
    print("\n" + "="*50)
    print("TRAINING SUMMARY")
    print("="*50)
    print(f"Final Training Loss: {results['train_losses'][-1]:.4f}")
    print(f"Final Validation Loss: {results['val_losses'][-1]:.4f}")
    print(f"Final Validation Accuracy: {results['val_accuracies'][-1]:.4f}")
    print(f"\nResults saved in: {trainer.tracker.get_run_dir()}")
    
    return results

if __name__ == "__main__":
    main()
