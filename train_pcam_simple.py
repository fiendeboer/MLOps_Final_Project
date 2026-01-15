#!/usr/bin/env python3
"""
Simple training script for PCAM MLP.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import sys
import json
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.ml_core.models.mlp import MLP
from src.ml_core.data.loader import get_dataloaders
from src.ml_core.solver.trainer import Trainer


def main():
    print("=== PCAM MLP Training ===")
    
    # Configuration
    config = {
        "data": {
            "data_path": "data/pcam",
            "batch_size": 32,
            "normalize": True,
            "clip_values": True,
            "num_workers": 4,
            "pin_memory": True,
        },
        "model": {
            "input_shape": [3, 96, 96],
            "hidden_units": [512, 256, 128],
            "num_classes": 2,
            "dropout_rate": 0.3,
        },
        "training": {
            "epochs": 3,
            "learning_rate": 0.001,
            "weight_decay": 1e-4,
            "save_dir": "experiments/simple_train",
        }
    }
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    #NEW: Enable deterministic algorithms
  
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)    
   
   # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader = get_dataloaders(config)
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Create model
    print("\nCreating model...")
    model = MLP(**config["model"])
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        config=config,
        device=device,
    )
    
    # Create save directory
    save_dir = Path(config["training"]["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Train
    print(f"\nStarting training for {config['training']['epochs']} epochs...")
    trainer.fit(train_loader, val_loader)
    
    # Save configuration
    config_path = save_dir / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Config saved to: {config_path}")
    
    # Plot training curves if losses were tracked
    if hasattr(trainer, 'train_losses') and trainer.train_losses:
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(trainer.train_losses) + 1)
        plt.plot(epochs, trainer.train_losses, 'b-', label='Training Loss', linewidth=2)
        plt.plot(epochs, trainer.val_losses, 'r-', label='Validation Loss', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('PCAM MLP Training Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plot_path = save_dir / "training_curves.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"Training plot saved to: {plot_path}")
        
        # Save losses to file
        losses = {
            'train_losses': trainer.train_losses,
            'val_losses': trainer.val_losses,
        }
        losses_path = save_dir / "losses.json"
        with open(losses_path, 'w') as f:
            json.dump(losses, f, indent=2)
        print(f"Losses saved to: {losses_path}")
    
    print("\n=== Training Complete ===")


if __name__ == "__main__":
    main()
