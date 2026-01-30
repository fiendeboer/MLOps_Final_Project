import time
from typing import Optional, Dict, List, Any, Tuple
from sklearn.metrics import f1_score
import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import lr_scheduler
from tqdm import tqdm
import numpy

from ..utils.tracker import ExperimentTracker, setup_logger


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: Dict[str, Any],
        device: str,
        tracker: Any,
        weights=None,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.tracker = tracker
        
        metrics_cfg = config.get("metrics", {})
        mlflow_cfg = config.get("mlflow", {})
        self.log_artifacts = bool(mlflow_cfg.get("log_artifacts", True))
        
        class_counts = torch.tensor([count_per_class])                                            
        class_weights = 1.0 / class_counts                                                                             
        class_weights = class_weights / class_weights.sum() * len(class_weights)                                       
        self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

        training_cfg = config.get("training", {})
        self.grad_norm_epochs = training_cfg.get("grad_norm_epochs", 2)
        self.max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))
        self.gradient_norms: Dict[int, Dict[str, List[float]]] = {}
        self.total_gradient_norms: Dict[int, List[float]] = {}

        # Track best validation loss
        self.best_val_loss = float("inf")

        # Lists to store losses and metrics for plotting / logging
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.val_accuracies: List[float] = []
        self.val_fbetas: List[float] = []
        self.val_roc_aucs: List[float] = []
        self.val_pr_aucs: List[float] = []
        self.val_f1s: List[float] = []
        self.val_mif1s: List[float] = []
        self.val_ma1s: List[float] = []
        self.val_pr_aucs: List[float] = []

        # Learning rate scheduler
        self.scheduler = self._create_scheduler()
        self.lr_history: List[float] = []  # Track LR per epoch

    # ------------------------------------------------------------------
    # Scheduler helpers
    # ------------------------------------------------------------------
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
            return lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode=scheduler_cfg.get("mode", "min"),
                factor=scheduler_cfg.get("factor", 0.1),
                patience=scheduler_cfg.get("patience", 5),
                min_lr=scheduler_cfg.get("min_lr", 1e-7),
            )
        elif scheduler_type == "step":
            return lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_cfg.get("step_size", 10),
                gamma=scheduler_cfg.get("gamma", 0.1),
            )
        elif scheduler_type == "exponential":
            return lr_scheduler.ExponentialLR(
                self.optimizer,
                gamma=scheduler_cfg.get("gamma", 0.95),
            )
        elif scheduler_type == "cosine":
            epochs = self.config.get("training", {}).get("epochs", 10)
            return lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=scheduler_cfg.get("T_max", epochs),
                eta_min=scheduler_cfg.get("eta_min", 1e-7),
            )
        else:
            print(f"Unknown scheduler type: {scheduler_type}, using no scheduler")
            return None

    def _get_current_lr(self) -> float:
        for param_group in self.optimizer.param_groups:
            return float(param_group["lr"])
        return 0.0

    def _step_scheduler(self, val_loss: float) -> None:
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()

   
    def _compute_gradient_norms(self) -> Tuple[Dict[str, float], float]:
        """
        Compute L2 norm of gradients for each layer and total.
        Returns (per_layer_norms, total_norm).
        """
        per_layer_norms: Dict[str, float] = {}
        total_norm_sq = 0.0

        for name, param in self.model.named_parameters():
            if param.grad is not None:
                layer_norm = param.grad.data.norm(2).item()
                per_layer_norms[name] = layer_norm
                total_norm_sq += layer_norm**2

        total_norm = float(total_norm_sq**0.5)
        return per_layer_norms, total_norm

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
        print(
            f"    Total Norm - Mean: {summary['total_grad_norm_mean']:.4f}, "
            f"Std: {summary['total_grad_norm_std']:.4f}"
        )
        print(
            f"    Total Norm - Min: {summary['total_grad_norm_min']:.4f}, "
            f"Max: {summary['total_grad_norm_max']:.4f}"
        )

        # Per-layer summary (top 5 by mean norm)
        if epoch in self.gradient_norms:
            layer_means = {
                layer_name: float(np.mean(norms))
                for layer_name, norms in self.gradient_norms[epoch].items()
            }
            sorted_layers = sorted(
                layer_means.items(), key=lambda x: x[1], reverse=True
            )
            print("    Top 5 layers by gradient norm:")
            for layer_name, mean_norm in sorted_layers[:5]:
                print(f"      {layer_name}: {mean_norm:.6f}")

        return summary

    def _save_gradient_norms(self) -> None:
        """Save gradient norms to JSON file in run dir, if available."""
        if not self.gradient_norms:
            return

        run_dir = self.tracker.get_run_dir()
        if run_dir is None:
            return

        grad_norm_path = Path(run_dir) / "gradient_norms.json"

        save_data = {
            "total_norms": {str(k): v for k, v in self.total_gradient_norms.items()},
            "per_layer_norms": {
                str(epoch): {layer: norms for layer, norms in layers.items()}
                for epoch, layers in self.gradient_norms.items()
            },
        }

        with open(grad_norm_path, "w") as f:
            json.dump(save_data, f, indent=2)

        print(f"  Gradient norms saved to: {grad_norm_path}")


    def train_epoch(self, dataloader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        correct = 0
        
        start_time = time.time()

        track_grads = epoch < self.grad_norm_epochs
        if track_grads:
            self.gradient_norms[epoch] = {}
            self.total_gradient_norms[epoch] = []

        for batch_idx, (data, targets) in enumerate(dataloader):
            if isinstance(data, (list, tuple)):
                data = [d.to(self.device, non_blocking=True).float() for d in data]
            else:
                data = data.to(self.device, non_blocking=True).float()

            targets = targets.to(self.device, non_blocking=True)

            if isinstance(data, (list, tuple)):
                outputs = self.model(*data) 
            else:
                outputs = self.model(data)
            loss = self.criterion(outputs, targets)

            self.optimizer.zero_grad()
            loss.backward()

            if track_grads:
                per_layer_norms, total_norm = self._compute_gradient_norms()
                self.total_gradient_norms[epoch].append(total_norm)
                for layer_name, norm in per_layer_norms.items():
                    self.gradient_norms[epoch].setdefault(layer_name, []).append(norm)

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.max_grad_norm
            )
            self.optimizer.step()

            if isinstance(data, (list, tuple)):
                batch_size = data[0].size(0)
            else:
                batch_size = data.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            probs = torch.softmax(outputs, dim=1)
            preds = probs.argmax(dim=1)
            correct += (preds == targets).sum().item()

        epoch_duration = time.time() - start_time
        throughput = total_samples / epoch_duration if epoch_duration > 0 else 0.0

        self.tracker.log_metrics(epoch, {"throughput": throughput})

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        accuracy = correct / total_samples if total_samples > 0 else 0.0

        return avg_loss, accuracy

    def validate(self, dataloader: DataLoader, epoch: int) -> Dict[str, Any]:
        self.model.eval()
        all_targets = []
        all_preds = []

        total_loss = 0.0
        total_samples = 0
        correct = 0
        latencies = []

        with torch.no_grad():
            for data, targets in dataloader:
                batch_start = time.time()
                
                if isinstance(data, (list, tuple)):
                    data = [d.to(self.device, non_blocking=True).float() for d in data]
                    batch_size = data[0].size(0)
                    outputs = self.model(*data)
                else:
                    data = data.to(self.device, non_blocking=True).float()
                    batch_size = data.size(0)
                    outputs = self.model(data)

<<<<<<< HEAD
                if self.device != 'cpu':
                    torch.cuda.synchronize()
                latencies.append(time.time() - batch_start)

                targets = targets.long().to(self.device)
=======
                targets = targets.long().to(self.device, non_blocking=True)
>>>>>>> 4b5426b (Improved GPU efficiency)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item() * batch_size
                total_samples += batch_size

                probs = torch.softmax(outputs, dim=1)
                preds = probs.argmax(dim=1)
                correct += (preds == targets).sum().item()

                all_targets.extend(targets.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())

        avg_latency = numpy.mean(latencies) if latencies else 0.0

        self.tracker.log_metrics(epoch, {"avg_inference_latency_batch": avg_latency})

        all_targets_arr = numpy.array(all_targets)
        all_preds_arr = numpy.array(all_preds)

        accuracy = correct / total_samples if total_samples > 0 else 0.0
        macro_f1 = f1_score(all_targets_arr, all_preds_arr, average="macro")
        micro_f1 = f1_score(all_targets_arr, all_preds_arr, average="micro")

        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0

        return {
            "val_loss": avg_loss,
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "all_targets": all_targets_arr,
            "all_preds": all_preds_arr,
        }


    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, Any]:
        epochs = self.config["training"]["epochs"]
        initial_lr = self._get_current_lr()
        scheduler_type = type(self.scheduler).__name__ if self.scheduler else "None"

        print("\n" + "=" * 60)
        print("STARTING TRAINING")
        print("=" * 60)
        print(f"Epochs: {epochs}")
        print(f"Device: {self.device}")
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        print(f"Initial LR: {initial_lr:.6f}")
        print(f"LR Scheduler: {scheduler_type}")
        print(f"Gradient norm tracking: first {self.grad_norm_epochs} epochs")
        print(f"Max grad norm: {self.max_grad_norm}")
        print("=" * 60 + "\n")

        num_workers = getattr(train_loader, 'num_workers', 0)
        self.tracker.log_metrics(0, {"dataloader_workers": float(num_workers)})

        for epoch in range(epochs):
            epoch_start = time.time()
            current_lr = self._get_current_lr()
            self.lr_history.append(current_lr)

            print(f"\nEpoch {epoch + 1}/{epochs} (LR: {current_lr:.6f})")
            print("-" * 40)

            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)

            val_metrics = self.validate(val_loader, epoch)
            val_loss = val_metrics["val_loss"]
            val_acc = val_metrics["accuracy"]
            macro_f1 = val_metrics["macro_f1"]
            micro_f1 = val_metrics["micro_f1"]

            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            self.val_f1s.append(macro_f1)
            self.val_mif1s.append(micro_f1)

            metrics_to_log = {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "val_macro_f1": macro_f1,
                "val_micro_f1": micro_f1,
                "learning_rate": current_lr
            }

<<<<<<< HEAD
	    epochs = self.config["training"]["epochs"]
	    initial_lr = self._get_current_lr()
	    scheduler_type = type(self.scheduler).__name__ if self.scheduler else "None"
=======
            self.tracker.log_metrics(epoch, metrics_to_log)
            y_true = val_metrics["all_targets"]  class_counts = torch.tensor([count_per_class])  # from your data                                               
  class_weights = 1.0 / class_counts                                                                             
  class_weights = class_weights / class_weights.sum() * len(class_weights)                                       
  self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
            y_pred = val_metrics["all_preds"]
>>>>>>> 4b5426b (Improved GPU efficiency)

	    print("\n" + "=" * 60)
	    print("STARTING TRAINING")
	    print("=" * 60)
	    print(f"Epochs: {epochs}")
	    print(f"Device: {self.device}")
	    print(f"Train samples: {len(train_loader.dataset)}")
	    print(f"Val samples: {len(val_loader.dataset)}")
	    print(f"Initial LR: {initial_lr:.6f}")
	    print(f"LR Scheduler: {scheduler_type}")
	    print(f"Gradient norm tracking: first {self.grad_norm_epochs} epochs")
	    print(f"Max grad norm: {self.max_grad_norm}")
	    print("=" * 60 + "\n")

	    for epoch in range(epochs):
	        epoch_start = time.time()
	        current_lr = self._get_current_lr()
	        self.lr_history.append(current_lr)

	        print(f"\nEpoch {epoch + 1}/{epochs} (LR: {current_lr:.6f})")
	        print("-" * 40)

	        train_loss, train_acc = self.train_epoch(train_loader, epoch)
	        self.train_losses.append(train_loss)

	        val_metrics = self.validate(val_loader)
	        val_loss = val_metrics["val_loss"]
	        val_acc = val_metrics["accuracy"]
	        macro_f1 = val_metrics["macro_f1"]
	        micro_f1 = val_metrics["micro_f1"]

	        self.val_losses.append(val_loss)
	        self.val_accuracies.append(val_acc)
	        self.val_f1s.append(macro_f1)
	        self.val_mif1s.append(micro_f1)

	        self._step_scheduler(val_loss)
	        new_lr = self._get_current_lr()

	        epoch_time = time.time() - epoch_start

	        print(f"\nEpoch {epoch + 1} Summary:")
	        print(f"  Train Loss: {train_loss:.4f}")
	        print(f"  Train Acc:  {train_acc:.4f}")
	        print(f"  Val Loss:   {val_loss:.4f}")
	        print(f"  Val Acc:    {val_acc:.4f}")
	        print(f"  Macro F1:  {macro_f1:.4f}")
	        print(f"  Micro F1:  {micro_f1:.4f}")
	        print(f"  LR:         {current_lr:.6f}", end="")
	        if new_lr != current_lr:
	            print(f" -> {new_lr:.6f} (adjusted)")
	        else:
	            print()
	        print(f"  Time:       {epoch_time:.2f}s")

	        save_dir = Path(self.config["training"]["save_dir"]) / "checkpoints"
	        save_dir.mkdir(parents=True, exist_ok=True)
	        checkpoint = {
	            "epoch": epoch,
	            "model_state_dict": self.model.state_dict(),
	            "optimizer_state_dict": self.optimizer.state_dict(),
	            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
	            "train_loss": train_loss,
	            "val_loss": val_loss,
	            "train_acc": train_acc,
	            "val_acc": val_acc,
	            "macro_f1": macro_f1,
	            "micro_f1": micro_f1,
	            "learning_rate": current_lr,
	        }

	        epoch_ckpt_path = save_dir / f"model_epoch_{epoch:03d}.pt"
	        torch.save(checkpoint, epoch_ckpt_path)
	        print(f"  Saved epoch checkpoint to: {epoch_ckpt_path}")

	        if val_loss < self.best_val_loss:
	            self.best_val_loss = val_loss
	            best_ckpt_path = save_dir / "best_model.pt"
	            torch.save(checkpoint, best_ckpt_path)
	            self.tracker.log_model(self.model)
	            print(f"  Updated best checkpoint to: {best_ckpt_path}")

	    self._save_gradient_norms()

	    print("\n" + "=" * 60)
	    print("TRAINING COMPLETE")
	    print("=" * 60)
	    print(f"Final Training Loss: {self.train_losses[-1]:.4f}")
	    print(f"Final Validation Loss: {self.val_losses[-1]:.4f}")
	    print(f"Final Validation Accuracy: {self.val_accuracies[-1]:.4f}")
	    print(f"Best Validation Loss: {self.best_val_loss:.4f}")
	    print(f"LR Schedule: {initial_lr:.6f} -> {self._get_current_lr():.6f}")
	    print(f"\nResults saved in: {self.tracker.get_run_dir()}")
	    print("=" * 60)

	    self.tracker.close()

	    return {
	        "train_losses": self.train_losses,
	        "val_losses": self.val_losses,
	        "val_accuracies": self.val_accuracies,
	        "val_macro_f1s": self.val_f1s,
	        "val_micro_f1s": self.val_mif1s,
	        "lr_history": self.lr_history,
	        "gradient_norms": self.gradient_norms,
	        "total_gradient_norms": self.total_gradient_norms,
	    }

            self._step_scheduler(val_loss)
            new_lr = self._get_current_lr()

            epoch_time = time.time() - epoch_start

            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Train Acc:  {train_acc:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Val Acc:    {val_acc:.4f}")
            print(f"  Macro F1:  {macro_f1:.4f}")
            print(f"  Micro F1:  {micro_f1:.4f}")
            print(f"  LR:         {current_lr:.6f}", end="")
            if new_lr != current_lr:
                print(f" -> {new_lr:.6f} (adjusted)")
            else:
                print()
            print(f"  Time:       {epoch_time:.2f}s")

            save_dir = Path(self.config["training"]["save_dir"]) / "checkpoints"
            save_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "macro_f1": macro_f1,
                "micro_f1": micro_f1,
                "learning_rate": current_lr,
            }

            epoch_ckpt_path = save_dir / f"model_epoch_{epoch:03d}.pt"
            torch.save(checkpoint, epoch_ckpt_path)
            print(f"  Saved epoch checkpoint to: {epoch_ckpt_path}")

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_ckpt_path = save_dir / "best_model.pt"
                torch.save(checkpoint, best_ckpt_path)
                self.tracker.log_model(self.model)
                print(f"  Updated best checkpoint to: {best_ckpt_path}")

        self._save_gradient_norms()

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Final Training Loss: {self.train_losses[-1]:.4f}")
        print(f"Final Validation Loss: {self.val_losses[-1]:.4f}")
        print(f"Final Validation Accuracy: {self.val_accuracies[-1]:.4f}")
        print(f"Best Validation Loss: {self.best_val_loss:.4f}")
        print(f"LR Schedule: {initial_lr:.6f} -> {self._get_current_lr():.6f}")
        print(f"\nResults saved in: {self.tracker.get_run_dir()}")
        print("=" * 60)

        self.tracker.close()

        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_accuracies": self.val_accuracies,
            "val_macro_f1s": self.val_f1s,
            "val_micro_f1s": self.val_mif1s,
            "lr_history": self.lr_history,
            "gradient_norms": self.gradient_norms,
            "total_gradient_norms": self.total_gradient_norms,
        }