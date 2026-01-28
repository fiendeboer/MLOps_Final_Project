import csv
import yaml
from pathlib import Path
from typing import Any, Dict
from torch.utils.tensorboard import SummaryWriter
import torch
import psutil
import GPUtil
import mlflow
import logging


class ExperimentTracker:
    """
    Experiment Tracker for logging metrics to CSV, TensorBoard, and MLflow,
    and saving model checkpoints.
    """
    def __init__(
        self,
        experiment_name: str,
        config: Dict[str, Any],
        base_dir: str = "experiments/results",
    ):
        self.run_dir = Path(base_dir) / experiment_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self._save_config(config)

        self.csv_path = self.run_dir / "metrics.csv"
        self.csv_file = open(self.csv_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)

        header = ["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1", "val_micro_f1"]
        self.csv_writer.writerow(header)

        self.tb_writer = SummaryWriter(log_dir=str(self.run_dir / "tensorboard_logs"))

        mlflow.start_run(run_name=experiment_name)
        self.mlflow_log_artifacts_enabled = config.get("mlflow", {}).get("log_artifacts", True)

    def _save_config(self, config: Dict[str, Any]):
        """Save the experiment configuration to a YAML file."""
        config_path = self.run_dir / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)
        print(f"Configuration saved to: {config_path}")


    def log_metrics(self, epoch: int, metrics: Dict[str, float]):
        """
        Log metrics to CSV, TensorBoard, and MLflow.
        Args:
            epoch (int): Epoch number.
            metrics (dict): Dictionary of metric names and values.
        """
        row = [epoch] + [metrics.get(col, None) for col in ["train_loss", "val_loss", "val_accuracy", "val_macro_f1", "val_micro_f1"]]
        self.csv_writer.writerow(row)
        self.csv_file.flush()

        for key, value in metrics.items():
            self.tb_writer.add_scalar(key, value, epoch)

        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=epoch)

        self._log_system_stats(epoch)

    def _log_system_stats(self, epoch: int):
        """Log GPU and CPU utilization to TensorBoard."""
        gpus = GPUtil.getGPUs()
        for gpu in gpus:
            self.tb_writer.add_scalar(f"GPU_{gpu.id}/Memory_Used_MB", gpu.memoryUsed, epoch)
            self.tb_writer.add_scalar(f"GPU_{gpu.id}/Memory_Total_MB", gpu.memoryTotal, epoch)
            self.tb_writer.add_scalar(f"GPU_{gpu.id}/Utilization_Percent", gpu.memoryUtil * 100, epoch)

        self.tb_writer.add_scalar("CPU/Usage_Percent", psutil.cpu_percent(), epoch)
        self.tb_writer.add_scalar("Memory/Available_MB", psutil.virtual_memory().available / 1024**2, epoch)

    def log_model(self, model: torch.nn.Module):
        """Log the model architecture to TensorBoard and MLflow."""
        device = next(model.parameters()).device

        dummy_visual = torch.randn(1, 1024).to(device)
        dummy_text = torch.randn(1, 768).to(device)

        self.tb_writer.add_graph(model, (dummy_visual, dummy_text))
        
        mlflow.pytorch.log_model(model, "model")

    def log_model_checkpoint(self, model: torch.nn.Module, epoch: int, optimizer: torch.optim.Optimizer):
        """Save model checkpoints."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        checkpoint_path = self.run_dir / f"checkpoint_epoch_{epoch:03d}.pth"
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
        if self.mlflow_log_artifacts_enabled:
            mlflow.log_artifact(str(checkpoint_path))

    def get_run_dir(self) -> str:
        """Return the directory where experiment results are stored."""
        return str(self.run_dir)

    def close(self):
        """Close resources (CSV, TensorBoard, MLflow)."""
        self.csv_file.close()
        self.tb_writer.close()
        mlflow.end_run()

def setup_logger(name: str = "MLOps_Project") -> logging.Logger:
        logger = logging.getLogger(name)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            
        return logger