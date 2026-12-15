"""Week 1: Mathematical Modeling — 3D Heat Equation PDE & Basic PyTorch Network.

Governing 3D Transient Turbine Blade Surface Heat Equation:
    dT/dt - alpha_eff * Laplacian_surf(T) + gamma(s) * (T - T_aw(x, y, z, BR)) = 0
    with thin-shell normal-flux condition: n . grad(T) = 0
    and initial condition: T(x, y, z, 0, BR) = T_0 = 650.0 K.

Also defines:
    - `is_blind_audit_zone(z, s_signed)`: spatial holdout mask where NO training data
      is provided so Mid-Project Review can prove PDE compliance in zero-data areas.
    - `Week1HeatMLP`: basic PyTorch MLP predicting T(x, y, z, t, BR) without physics loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class HeatEquationParams:
    alpha_eff_m2_s: float = 1.2e-5
    gamma_base_s_inv: float = 0.38
    t_initial_k: float = 650.0
    t_coolant_k: float = 620.0
    t_gas_base_k: float = 1150.0


def is_blind_audit_zone(z: np.ndarray, s_signed: np.ndarray) -> np.ndarray:
    """Boolean mask selecting the upper-span blind region withheld from supervised training.

    Region: Upper 45% span of the turbine blade (z > 0.065 m, covering tip & cooling hole #3).
    Zero labeled temperature measurements are provided here during training; only physics
    collocation points enforce the heat equation in this uninstrumented region.
    """
    return z > 0.065


class Week1HeatMLP(nn.Module):
    """Week 1 Basic PyTorch Network: predicts T_K from (x, y, z, t, BR)."""

    def __init__(
        self,
        input_min: Tuple[float, float, float, float, float],
        input_max: Tuple[float, float, float, float, float],
        t_ref_min_k: float = 600.0,
        t_ref_max_k: float = 1220.0,
        hidden_width: int = 128,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.register_buffer("in_min", torch.tensor(input_min, dtype=torch.float32))
        self.register_buffer("in_max", torch.tensor(input_max, dtype=torch.float32))
        self.register_buffer("t_ref_min", torch.tensor(t_ref_min_k, dtype=torch.float32))
        self.register_buffer("t_ref_max", torch.tensor(t_ref_max_k, dtype=torch.float32))

        layers = [nn.Linear(5, hidden_width), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_width, hidden_width), nn.Tanh()])
        layers.append(nn.Linear(hidden_width, 2))  # [T_norm, eta_logit]
        self.net = nn.Sequential(*layers)

    def normalize_inputs(self, coords_t_br: torch.Tensor) -> torch.Tensor:
        span = torch.clamp(self.in_max - self.in_min, min=1e-8)
        return 2.0 * (coords_t_br - self.in_min) / span - 1.0

    def forward(self, coords_t_br: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_norm = self.normalize_inputs(coords_t_br)
        out = self.net(x_norm)
        t_k = self.t_ref_min + out[:, 0:1] * (self.t_ref_max - self.t_ref_min)
        eta = torch.sigmoid(out[:, 1:2])
        return t_k, eta


def save_week1_checkpoint(model: Week1HeatMLP, path: str, metadata: Dict) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": {
                "input_min": model.in_min.cpu().tolist(),
                "input_max": model.in_max.cpu().tolist(),
                "t_ref_min_k": float(model.t_ref_min.cpu().item()),
                "t_ref_max_k": float(model.t_ref_max.cpu().item()),
            },
            "metadata": metadata,
        },
        path,
    )


def load_week1_checkpoint(path: str, device: str = "cpu") -> Tuple[Week1HeatMLP, Dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    model = Week1HeatMLP(
        input_min=tuple(cfg["input_min"]),
        input_max=tuple(cfg["input_max"]),
        t_ref_min_k=cfg["t_ref_min_k"],
        t_ref_max_k=cfg["t_ref_max_k"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt.get("metadata", {})

