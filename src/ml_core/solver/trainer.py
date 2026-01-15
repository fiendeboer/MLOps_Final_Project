
import json
import time
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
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

        # Gradient norm tracking
        self.grad_norm_epochs = config.get("training", {}).get("grad_norm_epochs", 2)
        self.gradient_norms = {}  # {epoch: {layer_name: [norms per batch]}}
        self.total_gradient_norms = {}  # {epoch: [total norms per batch]}

        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        self.lr_history = []  # Track LR per epoch

    def _create_scheduler(self) -> Optional[lr_scheduler.LRScheduler]:
        """
        Create learning rate scheduler based on config.

        Supported schedulers:
        - 'reduce_on_plateau': ReduceLROnPlateau (default)
        - 'step': StepLR
        - 'exponential': ExponentialLR
        - 'cosine': CosineAnnealingLR
        - None: No scheduler
        """
        scheduler_cfg = self.config.get("training", {}).get("scheduler", {})

        # Default to ReduceLROnPlateau if no scheduler config provided
        scheduler_type = scheduler_cfg.get("type", "reduce_on_plateau")

        if scheduler_type is None or scheduler_type == "none":
            print("No learning rate scheduler configured")
            return None

        if scheduler_type == "reduce_on_plateau":
            # Reduce LR when validation loss plateaus
            return lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=scheduler_cfg.get("mode", "min"),
                factor=scheduler_cfg.get("factor", 0.1),
                patience=scheduler_cfg.get("patience", 5),
                min_lr=scheduler_cfg.get("min_lr", 1e-7),
                verbose=True
            )
        elif scheduler_type == "step":
            # Decay LR by gamma every step_size epochs
            return lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_cfg.get("step_size", 10),
                gamma=scheduler_cfg.get("gamma", 0.1)
            )
        elif scheduler_type == "exponential":
            # Decay LR by gamma every epoch
            return lr_scheduler.ExponentialLR(
                self.optimizer,
                gamma=scheduler_cfg.get("gamma", 0.95)
            )
        elif scheduler_type == "cosine":
            # Cosine annealing
            epochs = self.config.get("training", {}).get("epochs", 10)
            return lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=scheduler_cfg.get("T_max", epochs),
                eta_min=scheduler_cfg.get("eta_min", 1e-7)
            )
        else:
            print(f"Unknown scheduler type: {scheduler_type}, using no scheduler")
            return None

    def _get_current_lr(self) -> float:
        """Get the current learning rate from the optimizer."""
        for param_group in self.optimizer.param_groups:
            return param_group['lr']
        return 0.0

    def _step_scheduler(self, val_loss: float) -> None:
        """Step the scheduler after validation."""
        if self.scheduler is None:
            return

        # ReduceLROnPlateau requires the metric to step
        if isinstance(self.scheduler, lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()

    def _compute_gradient_norms(self) -> Tuple[Dict[str, float], float]:
        """
        Compute L2 norm of gradients for each layer and total.
        Returns (per_layer_norms, total_norm).
        """
        per_layer_norms = {}
        total_norm_sq = 0.0

        for name, param in self.model.named_parameters():
            if param.grad is not None:
                layer_norm = param.grad.data.norm(2).item()
                per_layer_norms[name] = layer_norm
                total_norm_sq += layer_norm ** 2

        total_norm = total_norm_sq ** 0.5
        return per_layer_norms, total_norm

    def train_epoch(self, dataloader: DataLoader, epoch: int = 0) -> float:
        """Train for one epoch and return average loss"""
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        # Initialize gradient norm tracking for this epoch if within tracking range
        track_grads = epoch < self.grad_norm_epochs
        if track_grads:
            self.gradient_norms[epoch] = {}
            self.total_gradient_norms[epoch] = []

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

            # Track gradient norms before optimizer step (for first N epochs)
            if track_grads:
                per_layer_norms, total_norm = self._compute_gradient_norms()
                self.total_gradient_norms[epoch].append(total_norm)

                for layer_name, norm in per_layer_norms.items():
                    if layer_name not in self.gradient_norms[epoch]:
                        self.gradient_norms[epoch][layer_name] = []
                    self.gradient_norms[epoch][layer_name].append(norm)

            self.optimizer.step()

            # Track loss
            batch_size = data.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            # Print progress every 10 batches
            if batch_idx % 10 == 0:
                grad_info = f" | Grad Norm: {total_norm:.4f}" if track_grads else ""
                print(f"  Batch {batch_idx}/{len(dataloader)} - Loss: {loss.item():.4f}{grad_info}")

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

    def _print_gradient_norm_summary(self, epoch: int) -> Dict[str, float]:
        """Print and return gradient norm statistics for an epoch."""
        if epoch not in self.total_gradient_norms:
            return {}

        total_norms = self.total_gradient_norms[epoch]
        summary = {
            "total_grad_norm_mean": float(np.mean(total_norms)),
            "total_grad_norm_std": float(np.std(total_norms)),
            "total_grad_norm_min": float(np.min(total_norms)),
            "total_grad_norm_max": float(np.max(total_norms)),
        }

        print(f"\n  Gradient Norm Summary (Epoch {epoch + 1}):")
        print(f"    Total Norm - Mean: {summary['total_grad_norm_mean']:.4f}, "
              f"Std: {summary['total_grad_norm_std']:.4f}")
        print(f"    Total Norm - Min: {summary['total_grad_norm_min']:.4f}, "
              f"Max: {summary['total_grad_norm_max']:.4f}")

        # Per-layer summary (top 5 by mean norm)
        if epoch in self.gradient_norms:
            layer_means = {}
            for layer_name, norms in self.gradient_norms[epoch].items():
                layer_means[layer_name] = float(np.mean(norms))

            sorted_layers = sorted(layer_means.items(), key=lambda x: x[1], reverse=True)
            print(f"    Top 5 layers by gradient norm:")
            for layer_name, mean_norm in sorted_layers[:5]:
                print(f"      {layer_name}: {mean_norm:.6f}")

        return summary

    def _save_gradient_norms(self) -> None:
        """Save gradient norms to JSON file."""
        if not self.gradient_norms:
            return

        grad_norm_path = self.tracker.get_run_dir() / "gradient_norms.json"

        # Convert to serializable format
        save_data = {
            "total_norms": {str(k): v for k, v in self.total_gradient_norms.items()},
            "per_layer_norms": {
                str(epoch): {
                    layer: norms for layer, norms in layers.items()
                }
                for epoch, layers in self.gradient_norms.items()
            }
        }

        with open(grad_norm_path, 'w') as f:
            json.dump(save_data, f, indent=2)

        print(f"  Gradient norms saved to: {grad_norm_path}")

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, List[float]]:
        """Main training loop"""
        epochs = self.config["training"]["epochs"]
        initial_lr = self._get_current_lr()

        # Determine scheduler type for logging
        scheduler_type = "None"
        if self.scheduler is not None:
            scheduler_type = type(self.scheduler).__name__

        print(f"\n{'='*60}")
        print(f"STARTING TRAINING")
        print(f"{'='*60}")
        print(f"Epochs: {epochs}")
        print(f"Device: {self.device}")
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        print(f"Initial LR: {initial_lr:.6f}")
        print(f"LR Scheduler: {scheduler_type}")
        print(f"Gradient norm tracking: first {self.grad_norm_epochs} epochs")
        print(f"Results will be saved to: {self.tracker.get_run_dir()}")
        print(f"{'='*60}\n")

        for epoch in range(epochs):
            epoch_start = time.time()

            # Get current learning rate at start of epoch
            current_lr = self._get_current_lr()
            self.lr_history.append(current_lr)

            print(f"\nEpoch {epoch+1}/{epochs} (LR: {current_lr:.6f})")
            print("-" * 40)

            # Training (pass epoch for gradient tracking)
            train_loss = self.train_epoch(train_loader, epoch=epoch)
            self.train_losses.append(train_loss)

            # Validation
            val_loss, val_acc = self.validate(val_loader)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)

            # Step the learning rate scheduler
            self._step_scheduler(val_loss)
            new_lr = self._get_current_lr()

            epoch_time = time.time() - epoch_start

            # Print epoch results
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Val Acc:    {val_acc:.4f}")
            print(f"  LR:         {current_lr:.6f}", end="")
            if new_lr != current_lr:
                print(f" -> {new_lr:.6f} (adjusted)")
            else:
                print()
            print(f"  Time:       {epoch_time:.2f}s")

            # Print gradient norm summary for tracked epochs
            grad_norm_summary = {}
            if epoch < self.grad_norm_epochs:
                grad_norm_summary = self._print_gradient_norm_summary(epoch)

            # Log metrics to CSV (include gradient norms and LR)
            metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "learning_rate": current_lr,
                "epoch_time": epoch_time
            }
            metrics.update(grad_norm_summary)

            self.tracker.log_epoch_metrics(epoch=epoch, metrics=metrics)

            # Save checkpoint if it's the best so far
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'val_accuracy': val_acc,
                    'learning_rate': current_lr,
                }
                checkpoint_path = self.tracker.get_checkpoint_path(f"best_epoch_{epoch}.pt")
                torch.save(checkpoint, checkpoint_path)
                print(f"  Saved best checkpoint to: {checkpoint_path}")

        # Save gradient norms to file
        self._save_gradient_norms()

        # Final summary
        print(f"\n{'='*60}")
        print("TRAINING COMPLETE")
        print(f"{'='*60}")
        print(f"Final Training Loss: {self.train_losses[-1]:.4f}")
        print(f"Final Validation Loss: {self.val_losses[-1]:.4f}")
        print(f"Final Validation Accuracy: {self.val_accuracies[-1]:.4f}")
        print(f"Best Validation Loss: {self.best_val_loss:.4f}")
        print(f"LR Schedule: {initial_lr:.6f} -> {self._get_current_lr():.6f}")
        print(f"\nResults saved in: {self.tracker.get_run_dir()}")
        print(f"Metrics CSV: {self.tracker.get_metrics_path()}")
        print(f"{'='*60}")

        # Close tracker
        self.tracker.close()

        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_accuracies": self.val_accuracies,
            "lr_history": self.lr_history,
            "gradient_norms": self.gradient_norms,
            "total_gradient_norms": self.total_gradient_norms
        }



