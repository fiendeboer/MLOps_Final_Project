#!/usr/bin/env python3
"""
Plot training and validation losses from metrics.csv
"""
import pandas as pd
import matplotlib.pyplot as plt
import argparse
import sys
from pathlib import Path
import glob

def find_latest_metrics():
    """Find the most recent metrics.csv file"""
    pattern = "experiments/results/*/metrics.csv"
    files = glob.glob(pattern)
    if not files:
        print(f"No metrics.csv files found matching {pattern}")
        return None
    # Get the most recently modified file
    latest = max(files, key=lambda x: Path(x).stat().st_mtime)
    return latest

def plot_losses(csv_path, output_path="q9_training_curves.png"):
    """Plot training curves from CSV"""
    df = pd.read_csv(csv_path)
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot 1: Training and Validation Loss
    epochs = df['epoch'] + 1  # Make epochs start from 1 for display
    axes[0].plot(epochs, df['train_loss'], 'b-o', linewidth=2, markersize=8, label='Training Loss')
    axes[0].plot(epochs, df['val_loss'], 'r-s', linewidth=2, markersize=8, label='Validation Loss')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(epochs)
    
    # Plot 2: Validation Accuracy
    if 'val_accuracy' in df.columns:
        axes[1].plot(epochs, df['val_accuracy'], 'g-^', linewidth=2, markersize=8, label='Validation Accuracy')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_xticks(epochs)
        axes[1].set_ylim([0, 1.0])  # Accuracy is between 0 and 1
    
    # Add overall title
    plt.suptitle(f'Training Results ({len(df)} epochs)', fontsize=16, fontweight='bold', y=1.05)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"Plot saved to: {output_path}")
    print("\nMetrics Summary:")
    print(df.to_string(index=False))
    
    # Print statistics
    print(f"\nStatistics:")
    print(f"Final Training Loss: {df['train_loss'].iloc[-1]:.4f}")
    print(f"Final Validation Loss: {df['val_loss'].iloc[-1]:.4f}")
    if 'val_accuracy' in df.columns:
        print(f"Final Validation Accuracy: {df['val_accuracy'].iloc[-1]:.4f}")
    
    return df

def main():
    parser = argparse.ArgumentParser(description='Plot training curves from metrics.csv')
    parser.add_argument('--csv', type=str, help='Path to metrics.csv file (optional)')
    parser.add_argument('--output', type=str, default='q9_training_curves.png',
                       help='Output plot filename')
    
    args = parser.parse_args()
    
    # Find CSV file if not provided
    csv_path = args.csv
    if not csv_path:
        csv_path = find_latest_metrics()
        if not csv_path:
            print("Error: No metrics.csv file found. Please specify with --csv")
            return
    
    if not Path(csv_path).exists():
        print(f"Error: File not found: {csv_path}")
        return
    
    print(f"Loading metrics from: {csv_path}")
    plot_losses(csv_path, args.output)

if __name__ == "__main__":
    main()
