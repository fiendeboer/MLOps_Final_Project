from pathlib import Path
from typing import Callable, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class PCAMDataset(Dataset):
    """
    PatchCamelyon (PCAM) Dataset reader for H5 format.
    Implements H5 lazy loading and numerical clipping.
    """

    def __init__(
        self, 
        x_path: str, 
        y_path: str, 
        transform: Optional[Callable] = None,
        normalize: bool = True,
        clip_values: bool = True,
        clip_range: Tuple[float, float] = (0.0, 255.0),
        filter_data: bool = False
    ):
        self.x_path = Path(x_path)
        self.y_path = Path(y_path)
        self.transform = transform
        self.normalize = normalize
        self.clip_values = clip_values
        self.clip_range = clip_range
        self.filter_data = filter_data
        
        # 1. Check if files exist
        if not self.x_path.exists():
            raise FileNotFoundError(f"Image file not found: {self.x_path}")
        if not self.y_path.exists():
            raise FileNotFoundError(f"Label file not found: {self.y_path}")
        
        # 2. Get dataset length
        with h5py.File(self.x_path, 'r') as f_x:
            self._len = f_x['x'].shape[0]
        
        # Calculate normalization stats if needed
        if self.normalize:
            self.mean, self.std = self._calculate_statistics()
        else:
            self.mean, self.std = 0.0, 1.0
        
        # Filter indices if needed
        if self.filter_data:
            self._filter_indices = self._calculate_filter_indices()
            self._len = len(self._filter_indices)
        else:
            self._filter_indices = None
    
    @property
    def indices(self):
        """Expose filtered indices for testing."""
        return self._filter_indices
    
    def _calculate_statistics(self, sample_size: int = 1000) -> Tuple[float, float]:
        """Calculate mean and std from a sample of the data."""
        with h5py.File(self.x_path, 'r') as f:
            # Sample random indices
            indices = np.random.choice(f['x'].shape[0], 
                                     size=min(sample_size, f['x'].shape[0]), 
                                     replace=False)
            indices = np.sort(indices)  # Sort for HDF5
            sample = f['x'][indices].astype(np.float32)
        
        # Clip before calculating statistics
        if self.clip_values:
            sample = np.clip(sample, self.clip_range[0], self.clip_range[1])
        
        mean = np.mean(sample) / 255.0
        std = np.std(sample) / 255.0
        
        return mean, std
    
    def _calculate_filter_indices(self) -> np.ndarray:
        """Calculate indices to filter based on image mean."""
        with h5py.File(self.x_path, 'r') as f:
            # Calculate mean of each image
            all_means = []
            batch_size = 1000
            for i in range(0, f['x'].shape[0], batch_size):
                batch = f['x'][i:i+batch_size].astype(np.float32)
                batch_means = batch.mean(axis=(1, 2, 3))
                all_means.append(batch_means)
            
            all_means = np.concatenate(all_means)
        
        # Filter out outliers
        lower_bound = np.percentile(all_means, 1)
        upper_bound = np.percentile(all_means, 99)
        
        valid_indices = np.where((all_means >= lower_bound) & (all_means <= upper_bound))[0]
        return valid_indices

    def __len__(self) -> int:
        """Return length of dataset."""
        return self._len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Implement data retrieval with lazy loading.
        Returns image as (C, H, W) = (3, 96, 96)
        """
        # Apply filtering if enabled
        if self.filter_data and self._filter_indices is not None:
            original_idx = self._filter_indices[idx]
        else:
            original_idx = idx
        
        # Lazy loading from HDF5
        with h5py.File(self.x_path, 'r') as f_x, h5py.File(self.y_path, 'r') as f_y:
            image = f_x['x'][original_idx]  # Shape: (3, 96, 96), dtype: uint8
            label = f_y['y'][original_idx]  # Shape: (1,), dtype: uint8
        
        # Convert to tensor - HDF5 gives (C, H, W) = (3, 96, 96)
        image = torch.tensor(image, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long).squeeze()
        
        # Ensure correct shape: (C, H, W)
        # The tensor should already be (3, 96, 96) from HDF5
        # But let's explicitly check and fix if needed
        if image.dim() == 3:
            if image.shape[0] != 3:  # Not (C, H, W)
                # Might be (H, W, C), permute to (C, H, W)
                image = image.permute(2, 0, 1)
        
        # Numerical clipping
        if self.clip_values:
            image = torch.clamp(image, self.clip_range[0], self.clip_range[1])
        
        # Normalize
        if self.normalize:
            image = image / 255.0
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
            # Some transforms might change shape, ensure it's still (C, H, W)
            if image.dim() == 3 and image.shape[0] != 3:
                if image.shape[2] == 3:  # (H, W, C)
                    image = image.permute(2, 0, 1)
        
        return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Calculate class weights for handling imbalance.
        Returns weights for [class_0, class_1].
        """
        # Load all labels
        with h5py.File(self.y_path, 'r') as f:
            if self.filter_data and self._filter_indices is not None:
                labels = f['y'][self._filter_indices].flatten()
            else:
                labels = f['y'][:].flatten()
        
        class_counts = np.bincount(labels, minlength=2)
        total = len(labels)
        class_weights = total / (2.0 * class_counts)
        
        return torch.tensor(class_weights, dtype=torch.float32)
