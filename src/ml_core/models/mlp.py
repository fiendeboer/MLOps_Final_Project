from typing import Dict

import torch
import torch.nn as nn


def get_activation(name: str) -> nn.Module:
    """
    Map a string from the config to a PyTorch activation module.
    Extend this as needed.
    """
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    elif name == "gelu":
        return nn.GELU()
    elif name == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.01)
    elif name == "tanh":
        return nn.Tanh()
    elif name == "sigmoid":
        return nn.Sigmoid()
    else:
        raise ValueError(f"Unknown activation '{name}'. Supported: relu, gelu, leaky_relu, tanh, sigmoid.")


class MLP(nn.Module):
    def __init__(self, config: Dict):
        super().__init__()

        model_config = config["model"]
        self.input_dim = model_config["input_dim"]
        hidden_units = model_config["hidden_units"]
        num_classes = model_config["num_classes"]
        dropout_rate = model_config["dropout_rate"]

        activation_name = model_config.get("activation", "relu")
        activation_layer = get_activation(activation_name)

        layers = []
        in_features = self.input_dim

        for hidden in hidden_units:
            layers.append(nn.Linear(in_features, hidden))
            layers.append(activation_layer)
            layers.append(nn.Dropout(dropout_rate))
            in_features = hidden

        layers.append(nn.Linear(in_features, num_classes))
        self.model = nn.Sequential(*layers)

    def forward(self, visual_x: torch.Tensor, text_x: torch.Tensor) -> torch.Tensor:
        visual_x = visual_x.reshape(visual_x.shape[0], -1)
        text_x = text_x.reshape(text_x.shape[0], -1)

        combined_x = torch.cat((visual_x, text_x), dim=1)
        return self.model(combined_x)