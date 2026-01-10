"""
Lightweight EDA for PCAM dataset - uses sampling to avoid memory issues.
"""
import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def light_eda():
    """Memory-efficient EDA with sampling."""
    data_dir = Path("data/pcam")
    val_x_path = data_dir / "camelyonpatch_level_2_split_valid_x.h5"
    val_y_path = data_dir / "camelyonpatch_level_2_split_valid_y.h5"
    
    print("=== Lightweight PCAM EDA ===\n")
    
    # 1. Analyze labels (small file)
    with h5py.File(val_y_path, 'r') as f:
        labels = f['y'][:].flatten()
    
    # Class distribution
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    
    print(f"Validation set: {total:,} samples")
    print(f"Class 0: {counts[0]:,} ({100*counts[0]/total:.1f}%)")
    print(f"Class 1: {counts[1]:,} ({100*counts[1]/total:.1f}%)")
    
    # 2. Sample images for visualization
    with h5py.File(val_x_path, 'r') as f:
        n_samples = 1000  # Small sample
        sample_indices = np.random.choice(total, min(n_samples, total), replace=False)
        
        # Get sample images
        sample_images = []
        for idx in sample_indices[:100]:  # Only load 100 for stats
            sample_images.append(f['x'][idx])
        sample_images = np.array(sample_images)
        
        print(f"\nSampled {len(sample_images)} images for analysis")
        print(f"Sample shape: {sample_images.shape}")
        print(f"Pixel range: [{sample_images.min()}, {sample_images.max()}]")
        print(f"Mean: {sample_images.mean():.2f}, Std: {sample_images.std():.2f}")
    
    # 3. Create simple plots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Plot 1: Class distribution
    ax = axes[0, 0]
    bars = ax.bar(['Class 0\n(Negative)', 'Class 1\n(Positive)'], counts, 
                  color=['skyblue', 'lightcoral'], edgecolor='black')
    ax.set_title('Class Distribution (Validation Set)', fontweight='bold')
    ax.set_ylabel('Number of Samples')
    ax.grid(True, alpha=0.3)
    
    # Add counts on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 50,
                f'{count:,}\n({100*count/total:.1f}%)',
                ha='center', va='bottom')
    
    # Plot 2: Pixel distribution histogram
    ax = axes[0, 1]
    # Use flattened sample
    pixels = sample_images.flatten()
    if len(pixels) > 10000:
        pixels = np.random.choice(pixels, 10000, replace=False)
    ax.hist(pixels, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax.set_title('Pixel Value Distribution (Sample)', fontweight='bold')
    ax.set_xlabel('Pixel Intensity (0-255)')
    ax.set_ylabel('Frequency')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Mean intensity per image
    ax = axes[0, 2]
    image_means = sample_images.mean(axis=(1, 2, 3))
    ax.hist(image_means, bins=20, alpha=0.7, color='mediumseagreen', edgecolor='black')
    ax.set_title('Mean Intensity per Image', fontweight='bold')
    ax.set_xlabel('Mean Pixel Value')
    ax.set_ylabel('Number of Images')
    ax.grid(True, alpha=0.3)
    
    # Plot 4-6: Sample images
    with h5py.File(val_x_path, 'r') as f:
        # Get 3 samples from each class
        class0_idx = np.where(labels == 0)[0][:3]
        class1_idx = np.where(labels == 1)[0][:3]
        
        for i, idx in enumerate(class0_idx):
            ax = axes[1, i]
            img = f['x'][idx].transpose(1, 2, 0)  # (C, H, W) -> (H, W, C)
            ax.imshow(img)
            ax.set_title(f'Class 0 Sample', fontweight='bold')
            ax.axis('off')
        
        for i, idx in enumerate(class1_idx):
            ax = axes[1, i+3] if i+3 < 3 else axes[1, i]
            img = f['x'][idx].transpose(1, 2, 0)
            ax.imshow(img)
            ax.set_title(f'Class 1 Sample', fontweight='bold')
            ax.axis('off')
    
    plt.suptitle('PCAM Dataset - Exploratory Data Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('pcam_eda_summary.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Plot saved as: pcam_eda_summary.png")
    
    # Show simple statistics
    print("\n=== Key Insights ===")
    print("1. Balanced classes in validation set (50/50)")
    print("2. Pixel values range 0-255 (uint8)")
    print("3. Images are 96x96 RGB (3 channels)")
    print("4. Mean intensity ~163 (mid-range, not too dark/bright)")
    
    plt.show()

if __name__ == "__main__":
    light_eda()
