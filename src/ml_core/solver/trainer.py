import time
from typing import Any, Dict, Tuple, List
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..utils.tracker import ExperimentTracker


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: Dict[str, Any],
        device: str,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.config = config
        self.device = device
        
        # Loss function for binary classification
        self.criterion = nn.BCEWithLogitsLoss()

        # Initialize ExperimentTracker
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        experiment_name = f"{config['model']['name']}_{timestamp}"
        self.tracker = ExperimentTracker(
            experiment_name=experiment_name,
            config=config,
            base_dir=config["training"]["save_dir"]
        )
        
        # Track best validation loss
        self.best_val_loss = float('inf')
        
        # Lists to store losses for plotting
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []

	self.grad_norm_epochs = config.get("training", {}).get("grad_norm_epochs", 2)                     
	self.gradient_norms = {}  
	self.total_gradient_norms = {} 

    def train_epoch(self, dataloader: DataLoader) -> float:
        """Train for one epoch and return average loss"""
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        
        for batch_idx, (data, targets) in enumerate(dataloader):
            # Move data to device
            data = data.to(self.device)
            targets = targets.float().unsqueeze(1).to(self.device)  # Shape: [batch_size, 1]
            
            # Forward pass
            outputs = self.model(data)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Track loss
            batch_size = data.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            
            # Print progress every 10 batches
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}/{len(dataloader)} - Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        return avg_loss

    def validate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Validate and return loss and accuracy"""
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        correct = 0
        
        with torch.no_grad():
            for data, targets in dataloader:
                data = data.to(self.device)
                targets = targets.float().unsqueeze(1).to(self.device)
                
                outputs = self.model(data)
                loss = self.criterion(outputs, targets)
                
                # Calculate accuracy
                predictions = (torch.sigmoid(outputs) > 0.5).float()
                correct += (predictions == targets).sum().item()
                
                batch_size = data.size(0)
                total_loss += loss.item() * batch_size
                total_samples += batch_size
        
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        accuracy = correct / total_samples if total_samples > 0 else 0.0
        
        return avg_loss, accuracy

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, List[float]]:
        """Main training loop"""
        epochs = self.config["training"]["epochs"]
        
        print(f"\n{'='*60}")
        print(f"STARTING TRAINING")
        print(f"{'='*60}")
        print(f"Epochs: {epochs}")
        print(f"Device: {self.device}")
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        print(f"Results will be saved to: {self.tracker.get_run_dir()}")
        print(f"{'='*60}\n")
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 40)
            
            # Training
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validation
            val_loss, val_acc = self.validate(val_loader)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            epoch_time = time.time() - epoch_start
            
            # Print epoch results
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Val Acc:    {val_acc:.4f}")
            print(f"  Time:       {epoch_time:.2f}s")
            
            # Log metrics to CSV
            self.tracker.log_epoch_metrics(
                epoch=epoch,
                metrics={
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "epoch_time": epoch_time
                }
            )
            
            # Save checkpoint if it's the best so far
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'val_accuracy': val_acc,
                }
                checkpoint_path = self.tracker.get_checkpoint_path(f"best_epoch_{epoch}.pt")
                torch.save(checkpoint, checkpoint_path)
                print(f"  ✓ Saved best checkpoint to: {checkpoint_path}")
        
        # Final summary
        print(f"\n{'='*60}")
        print("TRAINING COMPLETE")
        print(f"{'='*60}")
        print(f"Final Training Loss: {self.train_losses[-1]:.4f}")
        print(f"Final Validation Loss: {self.val_losses[-1]:.4f}")
        print(f"Final Validation Accuracy: {self.val_accuracies[-1]:.4f}")
        print(f"Best Validation Loss: {self.best_val_loss:.4f}")
        print(f"\nResults saved in: {self.tracker.get_run_dir()}")
        print(f"Metrics CSV: {self.tracker.get_metrics_path()}")
        print(f"{'='*60}")
        
        # Close tracker
        self.tracker.close()
        
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_accuracies": self.val_accuracies
        }
