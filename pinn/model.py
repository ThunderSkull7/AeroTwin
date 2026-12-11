
"""Reusable AeroTwin 3D heat-equation neural network."""

import torch.nn as nn


class AeroTwinModel(nn.Module):
    """Map normalized (x, y, z, t) coordinates to a dimensionless output."""

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(4, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 1),
        )

    def forward(self, inputs):
        return self.network(inputs)
