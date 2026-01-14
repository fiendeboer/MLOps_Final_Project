#!/usr/bin/env python3
"""
Training script for CamelyonPatch dataset on Snellius
"""
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset, DataLoader
import h5py
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_core.solver.trainer import Trainer

class CamelyonPatchDataset(Dataset):
    def __init__(self, x_file, y_file, transform=None):
        """
        Args:
            x_file: Path to H5 file with images
            y_file: Path to H5 file with labels
            transform: Optional torchvision transforms
        """
        self.x_file = str(x_file)
        self.y_file = str(y_file)
        self.transform = transform
        
        # First, just try to open and check the files
        print(f"\nOpening {Path(x_file).name}...")
        with h5py.File(x_file, 'r') as f:
            print(f"  Keys in file: {list(f.keys())}")
            if 'x' in f:
                self.images_dataset = 'x'
            elif 'images' in f:
                self.images_dataset = 'images'
            elif 'features' in f:
                self.images_dataset = 'features'
            else:
                # Take the first dataset
                self.images_dataset = list(f.keys())[0]
            
            self.num_samples = f[self.images_dataset].shape[0]
            print(f"  Using dataset '{self.images_dataset}' with {self.num_samples} samples")
            print(f"  Shape: {f[self.images_dataset].shape}")
            print(f"  Dtype: {f[self.images_dataset].dtype}")
        
        print(f"\nOpening {Path(y_file).name}...")
        with h5py.File(y_file, 'r') as f:
            print(f"  Keys in file: {list(f.keys())}")
            if 'y' in f:
                self.labels_dataset = 'y'
            elif 'labels' in f:
                self.labels_dataset = 'labels'
            elif 'targets' in f:
                self.labels_dataset = 'targets'
            else:
                # Take the first dataset
                self.labels_dataset = list(f.keys())[0]
            
            labels_shape = f[self.labels_dataset].shape
            print(f"  Using dataset '{self.labels_dataset}' with shape {labels_shape}")
            print(f"  Dtype: {f[self.labels_dataset].dtype}")
            
            # Verify lengths match
            if labels_shape[0] != self.num_samples:
                print(f"  WARNING: Mismatch! Images: {self.num_samples}, Labels: {labels_shape[0]}")
                # Use the smaller size
                self.num_samples = min(self.num_samples, labels_shape[0])
                print(f"  Using {self.num_samples} samples")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Ensure idx is within bounds
        idx = min(idx, self.num_samples - 1)
        
        # Open files
        with h5py.File(self.x_file, 'r') as xf, h5py.File(self.y_file, 'r') as yf:
            image = xf[self.images_dataset][idx]
            label = yf[self.labels_dataset][idx]
        
        # Convert to torch tensors
        image = torch.from_numpy(np.array(image)).float()
        
        # Handle different image formats
        if image.dim() == 3:
            # Assuming (C, H, W) or (H, W, C)
            if image.shape[0] == 3:  # (C, H, W)
                pass
            elif image.shape[2] == 3:  # (H, W, C) -> (C, H, W)
                image = image.permute(2, 0, 1)
        
        # Normalize if values are 0-255
        if image.max() > 1.0:
            image = image / 255.0
        
        # Process label - convert to Long for CrossEntropyLoss
        label = torch.from_numpy(np.array(label)).float()
        
        # Handle different label shapes
        if label.dim() > 0:
            label = label.squeeze()
            if label.dim() > 0 and label.numel() > 1:
                # Multi-label or one-hot encoded
                label = label[0] if len(label) > 0 else 0.0
        
        # Ensure label is scalar
        if label.dim() > 0:
            label = label.item() if label.numel() == 1 else float(label[0])
        
        # Convert to Long type for CrossEntropyLoss
        label = torch.tensor(label, dtype=torch.long)
        
        # Apply transforms if specified
        if self.transform:
            image = self.transform(image)
            
        return image, label

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=2):  # Changed to 2 for binary classification with CrossEntropyLoss
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 24 * 24, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)  # Output 2 classes
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def main():
    # Config
    config = {
        "model": {
            "name": "camelyon_cnn"
        },
        "data": {
            "num_workers": 2,  # Reduced for stability
            "data_dir": "data/pcam"
        },
        "training": {
            "epochs": 2,  # Very small for testing
            "batch_size": 16,  # Smaller for testing
            "learning_rate": 0.001,
            "save_dir": "experiments/camelyon_results"
        }
    }
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Define dataset paths
    script_dir = Path(__file__).parent
    base_path = script_dir.parent / "data" / "pcam"
    
    # Only use files that exist
    train_x_path = base_path / "camelyonpatch_level_2_split_train_x.h5"
    train_y_path = base_path / "camelyonpatch_level_2_split_train_y.h5"
    valid_x_path = base_path / "camelyonpatch_level_2_split_valid_x.h5"
    valid_y_path = base_path / "camelyonpatch_level_2_split_valid_y.h5"
    
    # Check which files exist
    print("\nChecking dataset files:")
    required_files = [
        ("train_x", train_x_path),
        ("train_y", train_y_path),
        ("valid_x", valid_x_path),
        ("valid_y", valid_y_path),
    ]
    
    all_files_exist = True
    for name, path in required_files:
        exists = path.exists()
        print(f"  {name}: {'✓ FOUND' if exists else '✗ MISSING'}")
        if not exists:
            all_files_exist = False
    
    if not all_files_exist:
        print("\nERROR: Missing required dataset files!")
        return
    
    # Create datasets
    print("\n" + "="*60)
    print("Creating datasets...")
    print("="*60)
    
    try:
        train_dataset = CamelyonPatchDataset(train_x_path, train_y_path)
        val_dataset = CamelyonPatchDataset(valid_x_path, valid_y_path)
        
        print(f"\n✓ Datasets created successfully!")
        print(f"  Train samples: {len(train_dataset):,}")
        print(f"  Validation samples: {len(val_dataset):,}")
        
        # Test loading a few samples
        print("\nTesting sample loading...")
        for i in range(3):
            img, label = train_dataset[i]
            print(f"  Sample {i}: Image shape={img.shape}, label={label} (type: {label.dtype})")
        
    except Exception as e:
        print(f"\n✗ Error creating datasets: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=True,
        num_workers=0,  # Start with 0 for debugging
        pin_memory=False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config["training"]["batch_size"], 
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )
    
    # Test the data loader
    print("\nTesting data loader...")
    try:
        batch = next(iter(train_loader))
        images, labels = batch
        print(f"  Batch images shape: {images.shape}")
        print(f"  Batch labels shape: {labels.shape}")
        print(f"  Labels type: {labels.dtype}")
        print(f"  Labels: {labels[:5].tolist()}")
        print("✓ Data loader works!")
    except Exception as e:
        print(f"✗ Error in data loader: {e}")
        return
    
    # Initialize model - output 2 classes for CrossEntropyLoss
    print("\nInitializing model...")
    model = SimpleCNN(num_classes=2)  # Changed to 2 classes
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Move to device if GPU is available
    if device == "cuda":
        model = model.cuda()
        print("  Model moved to GPU")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    
    # Initialize trainer
    print("\nInitializing trainer...")
    try:
        # Initialize the trainer
        trainer = Trainer(
            model=model, 
            optimizer=optimizer, 
            config=config, 
            device=device
        )
        
        print("✓ Trainer initialized!")
        
        # Check what loss function the trainer is using
        print(f"  Trainer criterion: {trainer.criterion}")
        
        # If it's CrossEntropyLoss, make sure our labels are Long type
        # (They already are from the dataset class)
        
    except Exception as e:
        print(f"✗ Error initializing trainer: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Train
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    try:
        results = trainer.fit(train_loader, val_loader)
        print("\n✓ Training completed successfully!")
        
        # Check for results
        if results:
            print(f"\nTraining results: {results}")
            
    except Exception as e:
        print(f"\n✗ Error during training: {e}")
        import traceback
        traceback.print_exc()
        
        # Debug: Check what's happening in the trainer
        print("\nDebugging trainer setup:")
        print(f"  Model output shape test: {model(torch.randn(2, 3, 96, 96)).shape}")
        print(f"  Sample labels from loader: {next(iter(train_loader))[1][:5]}")
        print(f"  Sample labels dtype: {next(iter(train_loader))[1].dtype}")
        return
    
    # Verify CSV was created
    if hasattr(trainer, 'tracker'):
        csv_path = trainer.tracker.get_metrics_path()
        print(f"\nChecking for CSV file at: {csv_path}")
        
        if csv_path.exists():
            print("✓ CSV file created successfully!")
            with open(csv_path, 'r') as f:
                content = f.read().splitlines()
                print(f"\nFirst 5 lines of CSV:")
                for line in content[:5]:
                    print(f"  {line}")
        else:
            print("✗ CSV file not found!")
    else:
        print("\nNote: Trainer doesn't have a tracker attribute")
    
    print("\n" + "="*60)
    print("Script completed!")
    print("="*60)

if __name__ == "__main__":
    main()
