"""Physical parameters and 3D transient heat-equation residual for pinn/pinn.py.

Governing PDE:
    dT/dt - alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2) = 0

Constants match `pinn/training/losses.py` and the active Inconel 718
analytical benchmark (`pinn/models/aerotwin_physical_benchmark.pth`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List

import torch

from pinn.training.losses import (
    ALPHA,
    DELTA_T,
    T_MAX,
    T_MIN,
    T_REF,
    X_MAX,
    X_MIN,
    Y_MAX,
    Y_MIN,
    Z_MAX,
    Z_MIN,
)


@dataclass(frozen=True)
class DomainBounds:
    """Physical spatio-temporal bounding box for turbine_blade.stl."""

    x_min: float = X_MIN
    x_max: float = X_MAX
    y_min: float = Y_MIN
    y_max: float = Y_MAX
    z_min: float = Z_MIN
    z_max: float = Z_MAX
    t_min: float = T_MIN
    t_max: float = T_MAX

    @property
    def spatial_min(self) -> List[float]:
        return [self.x_min, self.y_min, self.z_min]

    @property
    def spatial_max(self) -> List[float]:
        return [self.x_max, self.y_max, self.z_max]

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "x": [self.x_min, self.x_max],
            "y": [self.y_min, self.y_max],
            "z": [self.z_min, self.z_max],
            "t": [self.t_min, self.t_max],
        }


@dataclass(frozen=True)
class PhysicsConfig:
    """Material and domain configuration for the 3D transient heat PDE."""

    alpha_m2_s: float = ALPHA
    t_ref_k: float = T_REF
    t_scale_k: float = DELTA_T
    material: str = "Inconel 718 reference at 298 K"
    bounds: DomainBounds = field(default_factory=DomainBounds)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_deepxde_pde(
    config: PhysicsConfig,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return a PyTorch-autograd residual callable for DeepXDE TimePDE.

    Inputs:
        x: Tensor of shape (N, 4) with columns [x, y, z, t] in SI units.
        y: Tensor of shape (N, 1) representing predicted temperature T [K].

    Returns:
        Tensor of shape (N, 1) representing dT/dt - alpha * Laplacian(T) [K/s].
    """
    alpha = float(config.alpha_m2_s)

    def pde(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(
            y,
            x,
            grad_outputs=torch.ones_like(y),
            create_graph=True,
        )[0]
        dy_dx = grads[:, 0:1]
        dy_dy = grads[:, 1:2]
        dy_dz = grads[:, 2:3]
        dy_dt = grads[:, 3:4]

        d2y_dx2 = torch.autograd.grad(
            dy_dx,
            x,
            grad_outputs=torch.ones_like(dy_dx),
            create_graph=True,
        )[0][:, 0:1]
        d2y_dy2 = torch.autograd.grad(
            dy_dy,
            x,
            grad_outputs=torch.ones_like(dy_dy),
            create_graph=True,
        )[0][:, 1:2]
        d2y_dz2 = torch.autograd.grad(
            dy_dz,
            x,
            grad_outputs=torch.ones_like(dy_dz),
            create_graph=True,
        )[0][:, 2:3]

        return dy_dt - alpha * (d2y_dx2 + d2y_dy2 + d2y_dz2)

    return pde
