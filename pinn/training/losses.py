"""Physics-informed loss terms for the AeroTwin 3D transient heat PINN."""

from __future__ import annotations

import torch
import torch.nn.functional as F

ALPHA = 3.200e-6
X_MIN, X_MAX = -0.067045, 0.001000
Y_MIN, Y_MAX = -0.000997, 0.038000
Z_MIN, Z_MAX = 0.000000, 0.020000
T_MIN, T_MAX = 0.0, 10.0

DX = X_MAX - X_MIN
DY = Y_MAX - Y_MIN
DZ = Z_MAX - Z_MIN
DT = T_MAX - T_MIN

T_REF = 800.0
DELTA_T = 500.0

DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "w_data": 1.0,
    "w_pde": 1.0,
    "w_bc": 1.0,
    "w_ic": 1.0,
}


def normalize_coordinates(raw_coords: torch.Tensor) -> torch.Tensor:
    """Map physical (x, y, z, t) coordinates to [-1, 1]^4."""
    mins = torch.tensor([X_MIN, Y_MIN, Z_MIN, T_MIN], dtype=raw_coords.dtype, device=raw_coords.device)
    maxs = torch.tensor([X_MAX, Y_MAX, Z_MAX, T_MAX], dtype=raw_coords.dtype, device=raw_coords.device)
    return 2.0 * (raw_coords - mins) / (maxs - mins) - 1.0


def calculate_physics_residual(
    model: torch.nn.Module,
    coordinates: torch.Tensor,
) -> torch.Tensor:
    """Calculate normalized 3D transient heat-equation residual."""
    coords = coordinates.detach().clone().requires_grad_(True)
    temperature_hat = model(coords)

    first_derivatives = torch.autograd.grad(
        temperature_hat,
        coords,
        grad_outputs=torch.ones_like(temperature_hat),
        create_graph=True,
    )[0]

    temperature_x = first_derivatives[:, 0:1]
    temperature_y = first_derivatives[:, 1:2]
    temperature_z = first_derivatives[:, 2:3]
    temperature_t = first_derivatives[:, 3:4]

    second_x = torch.autograd.grad(
        temperature_x,
        coords,
        grad_outputs=torch.ones_like(temperature_x),
        create_graph=True,
    )[0][:, 0:1]

    second_y = torch.autograd.grad(
        temperature_y,
        coords,
        grad_outputs=torch.ones_like(temperature_y),
        create_graph=True,
    )[0][:, 1:2]

    second_z = torch.autograd.grad(
        temperature_z,
        coords,
        grad_outputs=torch.ones_like(temperature_z),
        create_graph=True,
    )[0][:, 2:3]

    scale_x = 2.0 / DX
    scale_y = 2.0 / DY
    scale_z = 2.0 / DZ
    scale_t = 2.0 / DT

    return (
        scale_t * temperature_t
        - ALPHA * (
            scale_x**2 * second_x
            + scale_y**2 * second_y
            + scale_z**2 * second_z
        )
    )


def data_loss(
    model: torch.nn.Module,
    normalized_coords: torch.Tensor,
    target_t_hat: torch.Tensor,
) -> torch.Tensor:
    """Mean-squared error between predicted and observed normalized temperatures."""
    pred_t_hat = model(normalized_coords)
    return F.mse_loss(pred_t_hat, target_t_hat)


def pde_residual_loss(
    model: torch.nn.Module,
    normalized_coords: torch.Tensor,
) -> torch.Tensor:
    """Mean-squared PDE residual built on calculate_physics_residual."""
    residual = calculate_physics_residual(model, normalized_coords)
    return torch.mean(residual**2)


def bc_loss(
    model: torch.nn.Module,
    normalized_bc_coords: torch.Tensor,
    target_bc_t_hat: torch.Tensor,
) -> torch.Tensor:
    """Mean-squared boundary-condition error on normalized boundary coordinates."""
    pred_t_hat = model(normalized_bc_coords)
    return F.mse_loss(pred_t_hat, target_bc_t_hat)


def ic_loss(
    model: torch.nn.Module,
    normalized_ic_coords: torch.Tensor,
    target_ic_t_hat: torch.Tensor,
) -> torch.Tensor:
    """Mean-squared initial-condition error at t = 0 s (t_hat = -1)."""
    pred_t_hat = model(normalized_ic_coords)
    return F.mse_loss(pred_t_hat, target_ic_t_hat)


def weighted_total_loss(
    model: torch.nn.Module,
    *,
    data_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
    pde_coords: torch.Tensor | None = None,
    bc_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
    ic_batch: tuple[torch.Tensor, torch.Tensor] | None = None,
    weights: dict[str, float] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute separate loss terms and configurable weighted total loss."""
    w = {**DEFAULT_LOSS_WEIGHTS, **(weights or {})}
    device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    zero = torch.tensor(0.0, device=device)

    l_data = data_loss(model, *data_batch) if data_batch is not None else zero
    l_pde = pde_residual_loss(model, pde_coords) if pde_coords is not None else zero
    l_bc = bc_loss(model, *bc_batch) if bc_batch is not None else zero
    l_ic = ic_loss(model, *ic_batch) if ic_batch is not None else zero

    l_total = (
        w["w_data"] * l_data
        + w["w_pde"] * l_pde
        + w["w_bc"] * l_bc
        + w["w_ic"] * l_ic
    )

    return {
        "total": l_total,
        "L_data": l_data,
        "L_pde": l_pde,
        "L_bc": l_bc,
        "L_ic": l_ic,
    }
