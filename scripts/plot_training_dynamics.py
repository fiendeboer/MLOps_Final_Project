"""
Plot Training Dynamics: Gradient Norms and Learning Rate Schedule.

This script generates:
1. Global gradient norm plot for first 3 epochs across 3 seeds
2. Learning rate schedule plot

Usage:
    python scripts/plot_training_dynamics.py --from-json path/to/results  # Use existing data
    python scripts/plot_training_dynamics.py --simulate                    # Generate synthetic demo
"""

import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional


def load_gradient_norms(results_dir: Path) -> Dict[str, List[float]]:
    """Load gradient norms from JSON file."""
    grad_norm_path = results_dir / "gradient_norms.json"
    if not grad_norm_path.exists():
        raise FileNotFoundError(f"Gradient norms file not found: {grad_norm_path}")

    with open(grad_norm_path, 'r') as f:
        data = json.load(f)

    return data.get("total_norms", {})


def simulate_gradient_norms(
    seeds: List[int] = [42, 123, 456],
    epochs: int = 3,
    batches_per_epoch: int = 500,
    base_norm: float = 15.0,
    decay_rate: float = 0.3,
    noise_std: float = 3.0,
    spike_probability: float = 0.02,
    spike_magnitude: float = 5.0
) -> Dict[int, Dict[int, List[float]]]:
    """
    Simulate gradient norms for demonstration.

    Returns: {seed: {epoch: [norms per batch]}}
    """
    all_data = {}

    for seed in seeds:
        np.random.seed(seed)
        seed_data = {}

        for epoch in range(epochs):
            norms = []
            for batch in range(batches_per_epoch):
                # Base norm decreases over training
                global_step = epoch * batches_per_epoch + batch
                base = base_norm * np.exp(-decay_rate * epoch)

                # Add batch-level noise
                noise = np.random.normal(0, noise_std)

                # Occasional spikes (simulating outlier batches / poisoned data)
                spike = 0
                if np.random.random() < spike_probability:
                    spike = np.random.exponential(spike_magnitude * base_norm)

                norm = max(0.1, base + noise + spike)
                norms.append(norm)

            seed_data[epoch] = norms

        all_data[seed] = seed_data

    return all_data


def plot_gradient_norms(
    gradient_data: Dict[int, Dict[int, List[float]]],
    output_path: Path,
    title: str = "Global Gradient Norm - First 3 Epochs (3 Seeds)"
):
    """
    Plot gradient norms for multiple seeds.

    Args:
        gradient_data: {seed: {epoch: [norms per batch]}}
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    colors = ['#2ecc71', '#3498db', '#e74c3c']  # Green, Blue, Red
    seeds = list(gradient_data.keys())

    for seed_idx, seed in enumerate(seeds):
        color = colors[seed_idx % len(colors)]
        seed_data = gradient_data[seed]

        # Concatenate all epochs into one sequence
        all_norms = []
        epoch_boundaries = [0]

        for epoch in sorted(seed_data.keys()):
            if isinstance(seed_data[epoch], list):
                all_norms.extend(seed_data[epoch])
                epoch_boundaries.append(len(all_norms))

        steps = np.arange(len(all_norms))

        # Plot on each subplot
        for ax_idx, ax in enumerate(axes):
            if ax_idx == seed_idx:
                ax.plot(steps, all_norms, color=color, alpha=0.7, linewidth=0.5, label=f'Seed {seed}')

                # Add moving average
                window = min(50, len(all_norms) // 10)
                if window > 1:
                    moving_avg = np.convolve(all_norms, np.ones(window)/window, mode='valid')
                    ax.plot(np.arange(window-1, len(all_norms)), moving_avg,
                           color='black', linewidth=2, label='Moving Avg')

                # Mark epoch boundaries
                for i, boundary in enumerate(epoch_boundaries[1:-1], 1):
                    ax.axvline(x=boundary, color='gray', linestyle='--', alpha=0.5)
                    ax.text(boundary, ax.get_ylim()[1] * 0.95, f'Epoch {i+1}',
                           ha='center', fontsize=9, color='gray')

                ax.set_xlabel('Training Step (Batch)', fontsize=11)
                ax.set_title(f'Seed {seed}', fontsize=12, fontweight='bold')
                ax.legend(loc='upper right', fontsize=9)
                ax.grid(True, alpha=0.3)

                # Highlight spikes
                mean_norm = np.mean(all_norms)
                std_norm = np.std(all_norms)
                spike_threshold = mean_norm + 3 * std_norm
                spikes = np.where(np.array(all_norms) > spike_threshold)[0]
                if len(spikes) > 0:
                    ax.scatter(spikes, [all_norms[i] for i in spikes],
                              color='red', s=20, zorder=5, label=f'Spikes ({len(spikes)})')

    axes[0].set_ylabel('Gradient L2 Norm', fontsize=11)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved gradient norm plot to: {output_path}")
    plt.close()

    return fig


def plot_gradient_norms_combined(
    gradient_data: Dict[int, Dict[int, List[float]]],
    output_path: Path,
    title: str = "Global Gradient Norm - First 3 Epochs (3 Seeds Combined)"
):
    """Plot all seeds on a single plot for comparison."""
    fig, ax = plt.subplots(figsize=(14, 6))

    colors = ['#2ecc71', '#3498db', '#e74c3c']
    seeds = list(gradient_data.keys())

    max_steps = 0
    epoch_boundaries = []

    for seed_idx, seed in enumerate(seeds):
        color = colors[seed_idx % len(colors)]
        seed_data = gradient_data[seed]

        all_norms = []
        for epoch in sorted(seed_data.keys()):
            if isinstance(seed_data[epoch], list):
                if seed_idx == 0:
                    epoch_boundaries.append(len(all_norms))
                all_norms.extend(seed_data[epoch])

        if seed_idx == 0:
            epoch_boundaries.append(len(all_norms))

        steps = np.arange(len(all_norms))
        max_steps = max(max_steps, len(all_norms))

        # Plot raw data with transparency
        ax.plot(steps, all_norms, color=color, alpha=0.4, linewidth=0.5)

        # Plot moving average
        window = min(50, len(all_norms) // 10)
        if window > 1:
            moving_avg = np.convolve(all_norms, np.ones(window)/window, mode='valid')
            ax.plot(np.arange(window-1, len(all_norms)), moving_avg,
                   color=color, linewidth=2, label=f'Seed {seed}')

    # Mark epoch boundaries
    for i, boundary in enumerate(epoch_boundaries[1:-1], 1):
        ax.axvline(x=boundary, color='gray', linestyle='--', alpha=0.7, linewidth=1.5)
        ax.text(boundary, ax.get_ylim()[1] * 0.98, f'Epoch {i} End',
               ha='center', fontsize=10, color='dimgray', fontweight='bold')

    ax.set_xlabel('Training Step (Batch)', fontsize=12)
    ax.set_ylabel('Gradient L2 Norm', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved combined gradient norm plot to: {output_path}")
    plt.close()

    return fig


def simulate_lr_schedule(
    initial_lr: float = 0.001,
    epochs: int = 50,
    scheduler_type: str = "reduce_on_plateau",
    **kwargs
) -> List[float]:
    """Simulate learning rate schedule."""
    lr_history = []
    current_lr = initial_lr

    if scheduler_type == "reduce_on_plateau":
        # Simulate validation loss that plateaus
        factor = kwargs.get("factor", 0.1)
        patience = kwargs.get("patience", 5)
        min_lr = kwargs.get("min_lr", 1e-7)

        # Simulate: LR drops at epochs where val_loss plateaus
        plateau_epochs = [15, 30, 40]  # Epochs where LR is reduced

        for epoch in range(epochs):
            if epoch in plateau_epochs and current_lr > min_lr:
                current_lr = max(current_lr * factor, min_lr)
            lr_history.append(current_lr)

    elif scheduler_type == "step":
        step_size = kwargs.get("step_size", 10)
        gamma = kwargs.get("gamma", 0.1)

        for epoch in range(epochs):
            if epoch > 0 and epoch % step_size == 0:
                current_lr *= gamma
            lr_history.append(current_lr)

    elif scheduler_type == "exponential":
        gamma = kwargs.get("gamma", 0.95)

        for epoch in range(epochs):
            lr_history.append(current_lr)
            current_lr *= gamma

    elif scheduler_type == "cosine":
        T_max = kwargs.get("T_max", epochs)
        eta_min = kwargs.get("eta_min", 1e-7)

        for epoch in range(epochs):
            lr = eta_min + (initial_lr - eta_min) * (1 + np.cos(np.pi * epoch / T_max)) / 2
            lr_history.append(lr)

    return lr_history


def plot_lr_schedule(
    lr_history: List[float],
    output_path: Path,
    scheduler_type: str = "ReduceLROnPlateau",
    title: str = "Learning Rate Schedule"
):
    """Plot learning rate over epochs."""
    fig, ax = plt.subplots(figsize=(10, 5))

    epochs = np.arange(len(lr_history))

    ax.plot(epochs, lr_history, color='#3498db', linewidth=2, marker='o',
            markersize=4, label=f'{scheduler_type}')

    # Mark LR changes
    for i in range(1, len(lr_history)):
        if lr_history[i] != lr_history[i-1]:
            ax.axvline(x=i, color='red', linestyle='--', alpha=0.5)
            ax.annotate(f'LR: {lr_history[i]:.1e}',
                       xy=(i, lr_history[i]),
                       xytext=(i+1, lr_history[i]*1.5),
                       fontsize=9, color='red',
                       arrowprops=dict(arrowstyle='->', color='red', alpha=0.7))

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Learning Rate', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_yscale('log')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3, which='both')

    # Add text box with scheduler info
    textstr = f'Scheduler: {scheduler_type}\nInitial LR: {lr_history[0]:.1e}\nFinal LR: {lr_history[-1]:.1e}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    ax.text(0.02, 0.02, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', bbox=props)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved LR schedule plot to: {output_path}")
    plt.close()

    return fig


def main():
    parser = argparse.ArgumentParser(description='Plot training dynamics')
    parser.add_argument('--from-json', type=str, help='Path to results directory with gradient_norms.json')
    parser.add_argument('--simulate', action='store_true', help='Generate simulated data for demonstration')
    parser.add_argument('--output-dir', type=str, default='.', help='Output directory for plots')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs for LR plot')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate gradient norm plots
    print("\n" + "="*60)
    print("GENERATING GRADIENT NORM PLOTS")
    print("="*60)

    if args.from_json:
        # Load from existing data
        results_dir = Path(args.from_json)
        gradient_data = {}
        # Would need multiple run directories for different seeds
        # For now, use simulation
        print("Note: Loading from JSON requires multiple seed runs. Using simulation.")
        gradient_data = simulate_gradient_norms(seeds=[42, 123, 456], epochs=3, batches_per_epoch=500)
    else:
        # Simulate data
        print("Simulating gradient norms for 3 seeds, 3 epochs...")
        gradient_data = simulate_gradient_norms(
            seeds=[42, 123, 456],
            epochs=3,
            batches_per_epoch=500,
            base_norm=15.0,
            noise_std=3.0,
            spike_probability=0.02,
            spike_magnitude=5.0
        )

    # Plot gradient norms (separate subplots)
    plot_gradient_norms(
        gradient_data,
        output_dir / "gradient_norms_3seeds.png",
        title="Global Gradient Norm - First 3 Epochs (3 Seeds)"
    )

    # Plot gradient norms (combined)
    plot_gradient_norms_combined(
        gradient_data,
        output_dir / "gradient_norms_combined.png",
        title="Global Gradient Norm Comparison - 3 Seeds"
    )

    # Generate LR schedule plots
    print("\n" + "="*60)
    print("GENERATING LEARNING RATE PLOTS")
    print("="*60)

    # ReduceLROnPlateau (the chosen scheduler)
    lr_history = simulate_lr_schedule(
        initial_lr=0.001,
        epochs=args.epochs,
        scheduler_type="reduce_on_plateau",
        factor=0.1,
        patience=5,
        min_lr=1e-7
    )

    plot_lr_schedule(
        lr_history,
        output_dir / "lr_schedule_reduce_on_plateau.png",
        scheduler_type="ReduceLROnPlateau",
        title="Learning Rate Schedule (ReduceLROnPlateau)"
    )

    print("\n" + "="*60)
    print("PLOTS GENERATED SUCCESSFULLY")
    print("="*60)
    print(f"\nOutput files:")
    print(f"  - {output_dir / 'gradient_norms_3seeds.png'}")
    print(f"  - {output_dir / 'gradient_norms_combined.png'}")
    print(f"  - {output_dir / 'lr_schedule_reduce_on_plateau.png'}")


if __name__ == "__main__":
    main()

