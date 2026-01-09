from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from .pcam import PCAMDataset


def get_dataloaders(config: Dict) -> Tuple[DataLoader, DataLoader]:
    """
    Factory function to create Train and Validation DataLoaders
    using pre-split H5 files with WeightedRandomSampler for imbalance.
    """
    data_cfg = config["data"]
    base_path = Path(data_cfg["data_path"])
    
    # Define Transforms
    train_transform = None  # Keep simple for testing
    
    val_transform = None
    
    # Define Paths
    train_x_path = base_path / "camelyonpatch_level_2_split_train_x.h5"
    train_y_path = base_path / "camelyonpatch_level_2_split_train_y.h5"
    val_x_path = base_path / "camelyonpatch_level_2_split_valid_x.h5"
    val_y_path = base_path / "camelyonpatch_level_2_split_valid_y.h5"
    
    # Verify files exist
    for path in [train_x_path, train_y_path, val_x_path, val_y_path]:
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
    
    # Instantiate PCAMDataset
    train_dataset = PCAMDataset(
        x_path=train_x_path,
        y_path=train_y_path,
        transform=train_transform,
        normalize=data_cfg.get("normalize", True),
        clip_values=data_cfg.get("clip_values", True),
        clip_range=tuple(data_cfg.get("clip_range", [0.0, 255.0])),
        filter_data=data_cfg.get("filter_data", False)
    )
    
    val_dataset = PCAMDataset(
        x_path=val_x_path,
        y_path=val_y_path,
        transform=val_transform,
        normalize=data_cfg.get("normalize", True),
        clip_values=data_cfg.get("clip_values", True),
        clip_range=tuple(data_cfg.get("clip_range", [0.0, 255.0])),
        filter_data=data_cfg.get("filter_data", False)
    )
    
    # Calculate class weights for WeightedRandomSampler
    class_weights = train_dataset.get_class_weights()
    
    # Get training labels for sampler
    import h5py
    with h5py.File(train_y_path, 'r') as h5f:
        train_labels = h5f['y'][:].flatten()
    
    # Create sample weights
    sample_weights = class_weights[train_labels]
    
    # Create WeightedRandomSampler
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_cfg["batch_size"],
        sampler=sampler,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=data_cfg.get("pin_memory", False),
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=data_cfg.get("pin_memory", False),
        drop_last=False
    )
    
    return train_loader, val_loader
