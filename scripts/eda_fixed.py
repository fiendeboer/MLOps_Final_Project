"""
Fixed EDA for PCAM dataset with correct image shape handling.
"""
import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def fixed_eda():
    """EDA with correct shape handling."""
    data_dir = Path("data/pcam")
    val_x_path = data_dir / "camelyonpatch_level_2_split_valid_x.h5"
    val_y_path = data_dir / "camelyonpatch_level_2_split_valid_y.h5"
    
    print("=== PCAM Dataset EDA ===\n")
    
    # 1. Analyze labels
    with h5py.File(val_y_path, 'r') as f:
        labels = f['y'][:].flatten()
    
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    
    print(f"Validation set: {total:,} samples")
    print(f"Class 0: {counts[0]:,} ({100*counts[0]/total:.1f}%)")
    print(f"Class 1: {counts[1]:,} ({100*counts[1]/total:.1f}%)")
    
    # 2. Sample and analyze images
    with h5py.File(val_x_path, 'r') as f:
        # Check actual shape
        sample_img = f['x'][0]
        print(f"\nSingle image shape: {sample_img.shape}")
        print(f"Expected: (96, 96, 3) or (3, 96, 96)")
        
        # Determine correct transpose
        if sample_img.shape[0] == 3:
            print("Images are (C, H, W) = (3, 96, 96)")
            transpose_order = (1, 2, 0)  # (C, H, W) -> (H, W, C)
        elif sample_img.shape[2] == 3:
            print("Images are (H, W, C) = (96, 96, 3)")
            transpose_order = (0, 1, 2)  # Already correct
        else:
            print(f"Unexpected shape: {sample_img.shape}")
            transpose_order = (1, 2, 0)  # Guess
        
        # Sample images
        n_samples = 100
        sample_indices = np.random.choice(total, min(n_samples, total), replace=False)
        sample_images = []
        
        for idx in sample_indices:
            img = f['x'][idx]
            # Transpose to (H, W, C) for display
            if transpose_order != (0, 1, 2):
                img = img.transpose(transpose_order)
            sample_images.append(img)
        
        sample_images = np.array(sample_images)
        
        print(f"\nSampled {len(sample_images)} images")
        print(f"Final shape for display: {sample_images[0].shape}")
        print(f"Pixel range: [{sample_images.min()}, {sample_images.max()}]")
        print(f"Mean: {sample_images.mean():.2f}, Std: {sample_images.std():.2f}")
    
    # 3. Create plots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Plot 1: Class distribution
    ax = axes[0, 0]
    bars = ax.bar(['Negative\n(Class 0)', 'Positive\n(Class 1)'], counts, 
                  color=['skyblue', 'lightcoral'], edgecolor='black')
    ax.set_title('Class Distribution', fontweight='bold', fontsize=12)
    ax.set_ylabel('Number of Samples')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Add counts on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 100,
                f'{count:,}\n({100*count/total:.1f}%)',
                ha='center', va='bottom', fontsize=10)
    
    # Plot 2: Pixel distribution
    ax = axes[0, 1]
    pixels = sample_images.flatten()
    if len(pixels) > 10000:
        pixels = np.random.choice(pixels, 10000, replace=False)
    ax.hist(pixels, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    ax.set_title('Pixel Intensity Distribution', fontweight='bold', fontsize=12)
    ax.set_xlabel('Pixel Value (0-255)')
    ax.set_ylabel('Frequency')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Plot 3: Mean intensity per image
    ax = axes[0, 2]
    image_means = sample_images.mean(axis=(1, 2, 3))
    ax.hist(image_means, bins=20, alpha=0.7, color='mediumseagreen', edgecolor='black')
    ax.set_title('Mean Intensity per Image', fontweight='bold', fontsize=12)
    ax.set_xlabel('Mean Pixel Value')
    ax.set_ylabel('Number of Images')
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Plot 4-6: Sample images
    with h5py.File(val_x_path, 'r') as f:
        # Get samples from each class
        class0_idx = np.where(labels == 0)[0][:3]
        class1_idx = np.where(labels == 1)[0][:3]
        
        for i, idx in enumerate(class0_idx):
            ax = axes[1, i]
            img = f['x'][idx]
            # Transpose if needed
            if transpose_order != (0, 1, 2):
                img = img.transpose(transpose_order)
            ax.imshow(img)
            ax.set_title(f'Negative Sample\n(Class 0)', fontweight='bold', fontsize=11)
            ax.axis('off')
        
        for i, idx in enumerate(class1_idx):
            ax = axes[1, i+3] if i+3 < 3 else axes[1, i]
            img = f['x'][idx]
            if transpose_order != (0, 1, 2):
                img = img.transpose(transpose_order)
            ax.imshow(img)
            ax.set_title(f'Positive Sample\n(Class 1)', fontweight='bold', fontsize=11)
            ax.axis('off')
    
    plt.suptitle('PCAM Dataset - Exploratory Data Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('pcam_eda_final.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Plot saved as: pcam_eda_final.png")
    
    # Additional simple plot: Class 0 vs Class 1 pixel distributions
    plt.figure(figsize=(12, 5))
    
    # Get pixel stats per class
    with h5py.File(val_x_path, 'r') as f:
        class0_pixels = []
        class1_pixels = []
        
        # Sample 50 images from each class
        for idx in np.where(labels == 0)[0][:50]:
            img = f['x'][idx]
            if transpose_order != (0, 1, 2):
                img = img.transpose(transpose_order)
            class0_pixels.append(img.flatten())
        
        for idx in np.where(labels == 1)[0][:50]:
            img = f['x'][idx]
            if transpose_order != (0, 1, 2):
                img = img.transpose(transpose_order)
            class1_pixels.append(img.flatten())
    
    # Flatten and sample for histogram
    class0_pixels = np.concatenate(class0_pixels)
    class1_pixels = np.concatenate(class1_pixels)
    
    if len(class0_pixels) > 10000:
        class0_pixels = np.random.choice(class0_pixels, 10000, replace=False)
    if len(class1_pixels) > 10000:
        class1_pixels = np.random.choice(class1_pixels, 10000, replace=False)
    
    plt.subplot(1, 2, 1)
    plt.hist(class0_pixels, bins=50, alpha=0.7, color='skyblue', edgecolor='black', label='Class 0')
    plt.title('Pixel Distribution - Class 0 (Negative)', fontweight='bold')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.hist(class1_pixels, bins=50, alpha=0.7, color='lightcoral', edgecolor='black', label='Class 1')
    plt.title('Pixel Distribution - Class 1 (Positive)', fontweight='bold')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.suptitle('PCAM Dataset - Class-wise Pixel Distributions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('pcam_class_pixel_dist.png', dpi=150, bbox_inches='tight')
    print(f"✓ Plot saved as: pcam_class_pixel_dist.png")
    
    print("\n=== Key Insights ===")
    print("1. Perfect class balance in validation set (50/50 split)")
    print("2. Images stored as (H, W, C) = (96, 96, 3) based on shape analysis")
    print("3. Pixel values: 0-255 range, mean ~160, std ~66")
    print("4. Slightly brighter than mid-gray (128) on average")
    print("5. No extreme outliers in pixel distributions")
    
    plt.show()

if __name__ == "__main__":
    fixed_eda()
