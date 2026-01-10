"""
Exploratory Data Analysis for PCAM dataset.
"""
import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def analyze_dataset():
    """Main EDA function for PCAM dataset."""
    data_dir = Path("data/pcam")
    
    print("=== PCAM Dataset EDA ===\n")
    
    # 1. Check all files
    files = list(data_dir.glob("*.h5"))
    print(f"Found {len(files)} HDF5 files:")
    for f in files:
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name}: {size_mb:.2f} MB")
    
    # 2. Analyze validation split (smaller, faster)
    print("\n--- Analyzing Validation Split ---")
    val_x_path = data_dir / "camelyonpatch_level_2_split_valid_x.h5"
    val_y_path = data_dir / "camelyonpatch_level_2_split_valid_y.h5"
    
    with h5py.File(val_x_path, 'r') as f_x, h5py.File(val_y_path, 'r') as f_y:
        images = f_x['x'][:]
        labels = f_y['y'][:]
        
        print(f"Images shape: {images.shape}")  # (N, 3, 96, 96)
        print(f"Labels shape: {labels.shape}")  # (N, 1)
        print(f"Image dtype: {images.dtype}")
        print(f"Label dtype: {labels.dtype}")
        
        # 3. Class distribution
        unique, counts = np.unique(labels, return_counts=True)
        print(f"\nClass distribution:")
        for cls, count in zip(unique, counts):
            percentage = 100 * count / len(labels)
            print(f"  Class {cls}: {count:,} samples ({percentage:.1f}%)")
        
        # 4. Pixel statistics
        print(f"\nPixel statistics:")
        print(f"  Min: {images.min()}")
        print(f"  Max: {images.max()}")
        print(f"  Mean: {images.mean():.2f}")
        print(f"  Std: {images.std():.2f}")
        
        # 5. Sample a subset for visualization
        n_samples = min(1000, len(images))
        sample_indices = np.random.choice(len(images), n_samples, replace=False)
        sample_images = images[sample_indices]
        sample_labels = labels[sample_indices].flatten()
        
        # Create visualizations
        create_visualizations(sample_images, sample_labels, images, labels)

def create_visualizations(sample_images, sample_labels, all_images, all_labels):
    """Create EDA plots."""
    
    # Plot 1: Class distribution
    plt.figure(figsize=(12, 10))
    
    plt.subplot(2, 3, 1)
    unique, counts = np.unique(sample_labels, return_counts=True)
    plt.bar(unique, counts, color=['skyblue', 'lightcoral'])
    plt.title('Class Distribution (Sample)')
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.xticks([0, 1], ['Negative (0)', 'Positive (1)'])
    
    # Add percentages on bars
    for i, (cls, count) in enumerate(zip(unique, counts)):
        percentage = 100 * count / len(sample_labels)
        plt.text(cls, count + 5, f'{percentage:.1f}%', ha='center')
    
    # Plot 2: Pixel value distribution
    plt.subplot(2, 3, 2)
    # Flatten and sample pixels for histogram
    pixel_sample = all_images.flatten()
    if len(pixel_sample) > 100000:
        pixel_sample = np.random.choice(pixel_sample, 100000, replace=False)
    plt.hist(pixel_sample, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    plt.title('Pixel Value Distribution')
    plt.xlabel('Pixel Value (0-255)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Mean pixel intensity per image
    plt.subplot(2, 3, 3)
    image_means = sample_images.mean(axis=(1, 2, 3))
    plt.hist(image_means, bins=30, alpha=0.7, color='mediumseagreen', edgecolor='black')
    plt.title('Mean Pixel Intensity per Image')
    plt.xlabel('Mean Intensity')
    plt.ylabel('Number of Images')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Sample images from each class
    plt.subplot(2, 3, 4)
    # Find indices of positive and negative samples
    neg_indices = np.where(sample_labels == 0)[0][:2]
    pos_indices = np.where(sample_labels == 1)[0][:2]
    
    for i, idx in enumerate(neg_indices[:2]):
        plt.subplot(2, 3, 4 + i)
        img = sample_images[idx].transpose(1, 2, 0)  # (C, H, W) -> (H, W, C)
        plt.imshow(img)
        plt.title(f'Negative (Class 0)')
        plt.axis('off')
    
    for i, idx in enumerate(pos_indices[:2]):
        plt.subplot(2, 3, 6 + i)
        img = sample_images[idx].transpose(1, 2, 0)
        plt.imshow(img)
        plt.title(f'Positive (Class 1)')
        plt.axis('off')
    
    # Adjust layout for the sample images
    plt.subplots_adjust(wspace=0.3, hspace=0.4)
    
    # Plot 5: Channel-wise statistics
    plt.figure(figsize=(12, 4))
    channel_names = ['Red', 'Green', 'Blue']
    
    for i in range(3):
        plt.subplot(1, 3, i + 1)
        channel_data = all_images[:, i, :, :].flatten()
        if len(channel_data) > 100000:
            channel_data = np.random.choice(channel_data, 100000, replace=False)
        
        plt.hist(channel_data, bins=50, alpha=0.7, color='red' if i==0 else 'green' if i==1 else 'blue')
        plt.title(f'{channel_names[i]} Channel Distribution')
        plt.xlabel('Pixel Value')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Plot 6: Image size and aspect ratio (all are 96x96, but show for completeness)
    plt.figure(figsize=(8, 6))
    heights = all_images.shape[2] * np.ones(len(all_images))
    widths = all_images.shape[3] * np.ones(len(all_images))
    
    plt.scatter(widths[:100], heights[:100], alpha=0.6, color='purple')
    plt.title('Image Dimensions (All 96x96)')
    plt.xlabel('Width (pixels)')
    plt.ylabel('Height (pixels)')
    plt.grid(True, alpha=0.3)
    plt.xlim(90, 100)
    plt.ylim(90, 100)
    
    # Save plots
    plt.figure(1)
    plt.suptitle('PCAM Dataset EDA - Class Distribution & Sample Images', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('eda_class_distribution.png', dpi=150, bbox_inches='tight')
    
    plt.figure(2)
    plt.suptitle('PCAM Dataset EDA - Channel-wise Distributions', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig('eda_channel_distributions.png', dpi=150, bbox_inches='tight')
    
    plt.figure(3)
    plt.savefig('eda_image_dimensions.png', dpi=150, bbox_inches='tight')
    
    print(f"\nPlots saved as:")
    print(f"  - eda_class_distribution.png")
    print(f"  - eda_channel_distributions.png")
    print(f"  - eda_image_dimensions.png")
    
    plt.show()

if __name__ == "__main__":
    analyze_dataset()
