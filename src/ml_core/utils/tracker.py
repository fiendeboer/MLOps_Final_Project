import csv
import json
from pathlib import Path
from typing import Any, Dict
import yaml


class ExperimentTracker:
    def __init__(
        self,
        experiment_name: str,
        config: Dict[str, Any],
        base_dir: str = "experiments/results",
    ):
        self.run_dir = Path(base_dir) / experiment_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Save config to yaml
        config_path = self.run_dir / "config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        # Save config as JSON as well
        json_path = self.run_dir / "config.json"
        with open(json_path, 'w') as f:
            json.dump(config, f, indent=2)

        # Initialize CSV for metrics
        self.csv_path = self.run_dir / "metrics.csv"
        self.csv_file = open(self.csv_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        
        # Write CSV header - focus on losses
        self.csv_writer.writerow([
            "epoch", 
            "train_loss", 
            "val_loss", 
            "val_accuracy",
            "epoch_time"
        ])
        self.csv_file.flush()
        
        print(f"Tracker initialized. Results will be saved to: {self.run_dir}")

    def log_epoch_metrics(self, epoch: int, metrics: Dict[str, float]):
        """Log epoch-level metrics to CSV"""
        # Ensure we have all required metrics
        required_metrics = ["train_loss", "val_loss", "val_accuracy", "epoch_time"]
        
        # Prepare row
        row = [epoch]
        for metric in required_metrics:
            row.append(metrics.get(metric, 0.0))
        
        # Write to CSV
        self.csv_writer.writerow(row)
        self.csv_file.flush()
        
        print(f"Epoch {epoch} logged: train_loss={metrics.get('train_loss', 0.0):.4f}, "
              f"val_loss={metrics.get('val_loss', 0.0):.4f}")

    def get_checkpoint_path(self, filename: str) -> str:
        """Get full path for checkpoint file"""
        checkpoints_dir = self.run_dir / "checkpoints"
        checkpoints_dir.mkdir(exist_ok=True)
        return str(checkpoints_dir / filename)

    def close(self):
        """Close all file handlers"""
        if hasattr(self, 'csv_file'):
            self.csv_file.close()
            print("Tracker closed. Metrics saved to CSV.")
            
    def get_run_dir(self) -> Path:
        """Get the run directory path"""
        return self.run_dir
    
    def get_metrics_path(self) -> Path:
        """Get the metrics CSV file path"""
        return self.csv_path
