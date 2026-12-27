"""PyTorch neural network models and checkpoint helpers for pinn/pinn.py.

Grounded in the repository's 3D transient heat-conduction conventions
(`pinn/model.py` and `pinn/training/losses.py`). Does not alter
`pinn/models/aerotwin_physical_benchmark.pth` or `backend/` inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import torch
import torch.nn as nn

from physics.heat_equation import DomainBounds, PhysicsConfig
from pinn.training.losses import DELTA_T, T_REF


class _BoundedHeatMLP(nn.Module):
    """MLP mapping physical (x, y, z, t) coordinates to temperature in Kelvin.

    Normalizes inputs to [-1, 1]^4 using domain bounds and applies affine
    output scaling `T_K = output_offset + output_scale * net(x_hat)`.
    """

    def __init__(
        self,
        bounds: DomainBounds,
        hidden_layers: Sequence[int] = (64, 64, 64),
        input_dim: int = 4,
        output_offset: float = T_REF,
        output_scale: float = DELTA_T,
    ) -> None:
        super().__init__()
        self.bounds = bounds
        self.hidden_layers: tuple[int, ...] = tuple(hidden_layers)
        self.input_dim: int = input_dim
        self.output_offset: float = output_offset
        self.output_scale: float = output_scale
        self.regularizer = None

        mins = [*bounds.spatial_min, bounds.t_min]
        maxs = [*bounds.spatial_max, bounds.t_max]
        self.register_buffer("in_min", torch.tensor(mins, dtype=torch.float32))
        self.register_buffer("in_max", torch.tensor(maxs, dtype=torch.float32))

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for width in self.hidden_layers:
            linear = nn.Linear(in_features, width)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.Tanh())
            in_features = width
        head = nn.Linear(in_features, 1)
        nn.init.xavier_uniform_(head.weight)
        nn.init.zeros_(head.bias)
        layers.append(head)
        self.network = nn.Sequential(*layers)

    def normalize(self, coords: torch.Tensor) -> torch.Tensor:
        span = torch.clamp(self.in_max - self.in_min, min=1e-12)
        return 2.0 * (coords - self.in_min) / span - 1.0

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        norm_coords = self.normalize(coords)
        t_hat = self.network(norm_coords)
        return self.output_offset + self.output_scale * t_hat


class BasicHeatNN(_BoundedHeatMLP):
    """Baseline pure-PyTorch MLP for Week 1 supervised temperature regression."""


class AeroTwinPINN(_BoundedHeatMLP):
    """Physics-informed MLP for Week 2 DeepXDE + PyTorch autograd training."""


def save_model_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    physics_config: PhysicsConfig,
    model_type: str,
    training_metadata: Dict[str, Any] | None = None,
) -> Path:
    """Persist model state dict, bounds, and physics metadata to disk."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_offset = getattr(model, "output_offset", None)
    raw_scale = getattr(model, "output_scale", None)
    raw_layers = getattr(model, "hidden_layers", None)
    output_offset_val = (
        float(raw_offset)
        if isinstance(raw_offset, (int, float)) and not isinstance(raw_offset, bool)
        else physics_config.t_ref_k
    )
    output_scale_val = (
        float(raw_scale)
        if isinstance(raw_scale, (int, float)) and not isinstance(raw_scale, bool)
        else physics_config.t_scale_k
    )
    hidden_layers_val = (
        [w for w in raw_layers if isinstance(w, int) and not isinstance(w, bool)]
        if isinstance(raw_layers, Sequence) and not isinstance(raw_layers, (str, bytes))
        else []
    )
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_name": model_type,
        "model_type": model_type,
        "input_features": ["x", "y", "z", "t"],
        "input_normalization": "[-1, 1]",
        "coordinate_bounds": physics_config.bounds.to_dict(),
        "thermal_diffusivity_m2_s": physics_config.alpha_m2_s,
        "temperature_reference_k": physics_config.t_ref_k,
        "temperature_scale_k": physics_config.t_scale_k,
        "material": physics_config.material,
        "output_offset": output_offset_val,
        "output_scale": output_scale_val,
        "hidden_layers": hidden_layers_val,
        "training_metadata": training_metadata or {},
    }
    torch.save(payload, path)
    return path
