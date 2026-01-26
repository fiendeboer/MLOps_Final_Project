#!/usr/bin/env python3
"""
Training script for MLP model on PCAM dataset, with MLflow tracking.
"""
import math
import os
import sys
from pathlib import Path

import mlflow
import torch
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml_core.models.mlp import MLP
from src.ml_core.solver.trainer import Trainer
from src.ml_core.data.loader import get_dataloaders
from src.ml_core.utils.logging import seed_everything


def load_config(config_path: str = "configs/config.yaml"):
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def apply_env_overrides(config: dict):
    """
    Optionally override some hyperparameters from environment variables.

    - HP_LR: float, overrides training.learning_rate
    - HP_BS: int, overrides training.batch_size
    - HP_HIDDEN: comma-separated ints, overrides model.hidden_units
      e.g. "256,128" or "512,256,128"
    """
    training_cfg = config.setdefault("training", {})
    model_cfg = config.setdefault("model", {})

    # Learning rate override
    hp_lr = os.getenv("HP_LR")
    if hp_lr is not None:
        training_cfg["learning_rate"] = float(hp_lr)

    # Batch size override
    hp_bs = os.getenv("HP_BS")
    if hp_bs is not None:
        training_cfg["batch_size"] = int(hp_bs)

    # Hidden units override
    hp_hidden = os.getenv("HP_HIDDEN")
    if hp_hidden is not None:
        hidden_list = [int(x.strip()) for x in hp_hidden.split(",") if x.strip()]
        model_cfg["hidden_units"] = hidden_list

    return config



def _infer_input_shape_from_dim(input_dim: int, channels: int = 3):
    """Try to infer (C, H, W) from flattened input_dim assuming square H==W."""
    if input_dim % channels != 0:
        raise ValueError(
            f"Cannot infer spatial dims: input_dim={input_dim} is not divisible by channels={channels}"
        )
    hw = input_dim // channels
    side = int(math.isqrt(hw))
    if side * side != hw:
        raise ValueError(
            f"Cannot infer square spatial dims: input_dim={input_dim}, hw={hw} is not a perfect square"
        )
    return [channels, side, side]


def main():
    # ------------------------------------------------------------------
    # 1) Load config
    # ------------------------------------------------------------------
    config = load_config()

    config = apply_env_overrides(config)

    # MLflow config: only experiment name; URI comes from env or tracker
    mlflow_cfg = config.get("mlflow", {})
    
   
    experiment_name = mlflow_cfg.get("experiment_name", "pcam_assignment")
    mlflow.set_experiment(experiment_name)

    # ------------------------------------------------------------------
    # 2) Data config normalization
    # ------------------------------------------------------------------
    config.setdefault("data", {})
    data_cfg = config["data"]

    # Accept either "data_path" or "data_dir"
    if "data_path" not in data_cfg:
        if "data_dir" in data_cfg:
            data_cfg["data_path"] = data_cfg["data_dir"]
        else:
            raise KeyError("config['data'] must contain 'data_path' or 'data_dir'")

    # Ensure batch_size is present under data
    if "batch_size" not in data_cfg:
        if "batch_size" in config.get("training", {}):
            data_cfg["batch_size"] = config["training"]["batch_size"]

    # ------------------------------------------------------------------
    # 3) Reproducibility & device
    # ------------------------------------------------------------------
    seed = data_cfg.get("random_seed", 42)
    seed_everything(seed)


    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

    # Ensure data directory exists
    data_path = data_cfg["data_path"]
    os.makedirs(data_path, exist_ok=True)

    print(f"Seed: {seed}")

    # ------------------------------------------------------------------
    # 4) Dataloaders
    # ------------------------------------------------------------------
    print("Loading dataset...")
    train_loader, val_loader = get_dataloaders(config)

    # ------------------------------------------------------------------
    # 5) Model + optimizer + trainer
    # ------------------------------------------------------------------
    model_cfg = config.get("model", {})

    # input_shape: prefer explicit, else infer from input_dim
    if "input_shape" in model_cfg:
        input_shape = model_cfg["input_shape"]
    elif "input_dim" in model_cfg:
        input_shape = _infer_input_shape_from_dim(
            int(model_cfg["input_dim"]), channels=3
        )
        print(f"Inferred input_shape {input_shape} from input_dim {model_cfg['input_dim']}")
    else:
        raise KeyError("model config must contain 'input_shape' or 'input_dim'")

    # hidden units: accept hidden_units or hidden_dims
    hidden_units = model_cfg.get("hidden_units") or model_cfg.get("hidden_dims")
    if hidden_units is None:
        raise KeyError("model config must contain 'hidden_units' or 'hidden_dims'")

    # num_classes: accept num_classes or output_dim (default 2)
    num_classes = model_cfg.get("num_classes", model_cfg.get("output_dim", 2))

    # dropout: accept dropout_rate or dropout
    dropout_rate = model_cfg.get("dropout_rate", model_cfg.get("dropout", 0.2))


    model_cfg = config.get("model", {})
    input_shape = model_cfg["input_shape"]
    hidden_units = model_cfg["hidden_units"]
    num_classes = model_cfg["num_classes"]
    dropout_rate = model_cfg["dropout_rate"]


    print("Initializing model...")
    model = MLP(config).to(device)


    # Optimizer
    opt_cfg = config.get("training", {})
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=opt_cfg.get("learning_rate", 1e-3),
        weight_decay=opt_cfg.get("weight_decay", 0.0),
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        config=config,
        device=device,
    )

    # ------------------------------------------------------------------
    # 6) MLflow helper: log params, train, and log metrics
    # ------------------------------------------------------------------
    def _log_and_train():
        mlflow.log_params(
            {
                "model_name": model_cfg.get("name", "mlp"),
                "input_dim": model_cfg.get("input_dim"),
                "hidden_units": ",".join(map(str, hidden_units)),
                "num_classes": num_classes,
                "dropout_rate": dropout_rate,
                "batch_size": data_cfg["batch_size"],
                "learning_rate": opt_cfg.get("learning_rate", 1e-3),
                "weight_decay": opt_cfg.get("weight_decay", 0.0),
                "epochs": opt_cfg.get("epochs"),
            }
        )

        print("\nStarting training...")
        results = trainer.fit(train_loader, val_loader)

        # Final metrics
        if results["train_losses"]:
            mlflow.log_metric("train_loss_final", results["train_losses"][-1])
        if results["val_losses"]:
            mlflow.log_metric("val_loss_final", results["val_losses"][-1])
        if results["val_accuracies"]:
            mlflow.log_metric("val_accuracy_final", results["val_accuracies"][-1])
        if results["val_fbetas"]:
            mlflow.log_metric("val_fbeta_final", results["val_fbetas"][-1])
        if results["val_roc_aucs"]:
            mlflow.log_metric("val_roc_auc_final", results["val_roc_aucs"][-1])
        if results["val_pr_aucs"]:
            mlflow.log_metric("val_pr_auc_final", results["val_pr_aucs"][-1])

        # Per-epoch metrics are already logged via ExperimentTracker

        # Log artifacts from ExperimentTracker run directory
        run_dir = trainer.tracker.get_run_dir()
        log_artifacts = bool(mlflow_cfg.get("log_artifacts", True))
        if log_artifacts and run_dir and os.path.isdir(run_dir):
            mlflow.log_artifacts(run_dir, artifact_path="experiment_outputs")

        return results

    # ------------------------------------------------------------------
    # 7) Use existing MLflow run if active; otherwise create new
    # ------------------------------------------------------------------
    active_run = mlflow.active_run()
    if active_run is None:
        print("No active MLflow run; starting a new one.")
        with mlflow.start_run(run_name="mlp_pcam_run"):
            results = _log_and_train()
    else:
        print(f"Using existing MLflow run: {active_run.info.run_id}")
        results = _log_and_train()

    # Final console summary
    print("\n" + "=" * 50)
    print("TRAINING SUMMARY")
    print("=" * 50)
    print(f"Final Training Loss: {results['train_losses'][-1]:.4f}")
    print(f"Final Validation Loss: {results['val_losses'][-1]:.4f}")
    print(f"Final Validation Accuracy: {results['val_accuracies'][-1]:.4f}")
    if results.get("val_fbetas"):
        print(f"Final Validation F-beta: {results['val_fbetas'][-1]:.4f}")
    if results.get("val_roc_aucs"):
        print(f"Final Validation ROC AUC: {results['val_roc_aucs'][-1]:.4f}")
    if results.get("val_pr_aucs"):
        print(f"Final Validation PR AUC: {results['val_pr_aucs'][-1]:.4f}")
    print(f"\nResults saved in: {trainer.tracker.get_run_dir()}")


if __name__ == "__main__":
    main()
