from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(
        self,
        input_shape: List[int],
        hidden_units: List[int],
        num_classes: int = 2,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        
        # Calculate flattened input dimension
        # input_shape = [channels, height, width] = [3, 96, 96]
        self.input_dim = input_shape[0] * input_shape[1] * input_shape[2]  # 3 * 96 * 96 = 27648
        
        # Build the MLP architecture
        layers = []
        
        # Start with flatten layer
        layers.append(nn.Flatten())
        
        # First layer: flattened input -> first hidden unit
        prev_dim = self.input_dim
        for i, hidden_dim in enumerate(hidden_units):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer: last hidden -> num_classes
        layers.append(nn.Linear(prev_dim, num_classes))
        
        # Create sequential model
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Forward pass through the sequential model
        return self.model(x)
