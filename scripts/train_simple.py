#!/usr/bin/env python3
"""
Simple training script to verify loss logging works.
"""
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
import yaml
import sys
import random
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_core.solver.trainer import Trainer

def set_seed(seed=42):
    """Set all random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if using multi-GPU
    
    # Enable deterministic algorithms
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # For CUDA >= 10.2

# Create a simple mock dataset for testing
class MockDataset(Dataset):
    def __init__(self, num_samples=100, seed=42):
        self.num_samples = num_samples
        # Use deterministic random generation
        torch.manual_seed(seed)
        # Mock data: random images and binary labels
        self.images = torch.randn(num_samples, 3, 96, 96)
        self.labels = torch.randint(0, 2, (num_samples,)).float()
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

# Simple MLP model for testing
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(3*96*96, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
    
    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def main():
    # Set seed for reproducibility FIRST
    set_seed(42)
    
    # Simple config
    config = {
        "model": {
            "name": "test_mlp"
        },
        "data": {
            "num_workers": 2
        },
        "training": {
            "epochs": 3,
            "batch_size": 16,
            "learning_rate": 0.001,
            "save_dir": "experiments/results"
        }
    }
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create mock datasets with fixed seed
    train_dataset = MockDataset(200, seed=42)
    val_dataset = MockDataset(50, seed=43)  # Different seed for validation
    
    # Create generators with fixed seeds for DataLoader
    train_generator = torch.Generator()
    train_generator.manual_seed(42)
    val_generator = torch.Generator()
    val_generator.manual_seed(43)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=True,
        generator=train_generator,
        num_workers=config["data"]["num_workers"]
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=False,
        generator=val_generator,
        num_workers=config["data"]["num_workers"]
    )
    
    # Initialize model with deterministic weight initialization
    model = SimpleMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    
    # Initialize trainer
    trainer = Trainer(model, optimizer, config, device)
    
    # Train
    results = trainer.fit(train_loader, val_loader)
    
    # Verify CSV was created
    csv_path = trainer.tracker.get_metrics_path()
    print(f"\nChecking CSV file at: {csv_path}")
    
    if csv_path.exists():
        with open(csv_path, 'r') as f:
            content = f.read()
            print("CSV content:")
            print(content)
    else:
        print("ERROR: CSV file not created!")
    
    return results

if __name__ == "__main__":
    main()
