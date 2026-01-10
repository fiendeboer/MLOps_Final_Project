"""
Quick test of training loop.
"""
import torch
import torch.optim as optim
from ml_core.data.loader import get_dataloaders
from ml_core.models.mlp import MLP
from ml_core.solver.trainer import Trainer

# Minimal config for testing
config = {
    "data": {
        "data_path": "data/pcam",
        "batch_size": 8,  # Small for testing
        "num_workers": 0,  # 0 for debugging
        "normalize": True,
        "clip_values": True,
    },
    "model": {
        "input_shape": [3, 96, 96],
        "hidden_units": [64, 32],  # Smaller for testing
        "num_classes": 2,
        "dropout_rate": 0.2
    },
    "training": {
        "epochs": 1,  # Just 1 epoch for test
        "learning_rate": 0.001,
    }
}

print("Testing training setup...")

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Get dataloaders
print("Getting dataloaders...")
try:
    train_loader, val_loader = get_dataloaders(config)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
except Exception as e:
    print(f"Error getting dataloaders: {e}")
    exit(1)

# Create model
print("Creating model...")
model = MLP(**config["model"])
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Test forward pass
print("Testing forward pass...")
sample_batch = next(iter(train_loader))
images, labels = sample_batch
output = model(images)
print(f"Input shape: {images.shape}")
print(f"Output shape: {output.shape}")
print(f"Labels shape: {labels.shape}")

# Create optimizer and trainer
optimizer = optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
trainer = Trainer(model, optimizer, config, device)

# Train for 1 epoch
print("\nTraining 1 epoch...")
trainer.fit(train_loader, val_loader)

print("\n✓ Test completed successfully!")
