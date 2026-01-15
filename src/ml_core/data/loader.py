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
    train_transform = None  # Keep simple for now
    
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
    
    # Instantiate PCAMDataset for train and val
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
    print(f"Class weights: {class_weights}")
    
    # Get all training labels for sampler
    import h5py
    with h5py.File(train_y_path, 'r') as h5f:
        train_labels = h5f['y'][:].flatten()
    
    # FIX: Create sample_weights by mapping each label to its class weight
    # Convert labels to torch tensor of type long
    train_labels_tensor = torch.from_numpy(train_labels).long()
    sample_weights = class_weights[train_labels_tensor]
    
    # Create WeightedRandomSampler
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True
    )
    

    generator = torch.Generator()
    generator.manual_seed(42)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_cfg["batch_size"],
        sampler=sampler,  # Use sampler instead of shuffle
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=data_cfg.get("pin_memory", False),
        drop_last=True,
        generator=generator
    )
   
    val_loader = DataLoader(
        val_dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg.get("num_workers", 0),
        pin_memory=data_cfg.get("pin_memory", False),
        drop_last=False
    )
    
    # Log dataset statistics
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Batch size: {data_cfg['batch_size']}")
    
    return train_loader, val_loader
