import torch
from torch import nn

class PINN(nn.Module):
    """Fully connected network: (x, y) -> (u, v, p)."""
    def __init__(self, hidden_width=64, hidden_layers=4):
        super().__init__()
        layers = []
        in_features = 2
        for _ in range(hidden_layers):
            layers += [nn.Linear(in_features, hidden_width), nn.Tanh()]
            in_features = hidden_width
        layers.append(nn.Linear(in_features, 3))
        self.network = nn.Sequential(*layers)

        # Xavier initialization is a sensible starting point for tanh networks.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, coordinates):
        return self.network(coordinates)
