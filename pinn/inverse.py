"""PyTorch inverse PINN for thermal conductivity (k) recovery and multi-timestep inference.

Implements the Week 3 inverse thermal-conductivity formulation grounded in:
- docs/mathematics/inverse_conductivity_formulation.md
- docs/mathematics/notation_and_parameters.md
- docs/api/inverse-problem-contract.md
- scripts/eval/evaluate_inverse_k.py

Does not modify `backend/` or `pinn/models/aerotwin_physical_benchmark.pth`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from pinn.model import AeroTwinModel
from pinn.training.losses import (
    DELTA_T,
    DT,
    DX,
    DY,
    DZ,
    T_REF,
    normalize_coordinates,
)

# Verified Inconel 718 reference constants (fixed to preserve k identifiability)
RHO_FIXED_KG_M3 = 8190.0
C_P_FIXED_J_KGK = 435.0
RHO_CP_FIXED = RHO_FIXED_KG_M3 * C_P_FIXED_J_KGK  # 3,562,650.0 J/(m^3*K)

K_MIN_W_MK = 5.0
K_MAX_W_MK = 40.0
K_REFERENCE_W_MK = 11.4
DEFAULT_INITIAL_K_W_MK = 20.0


class ConductivityParameter(nn.Module):
    """Strictly positive, bounded trainable thermal conductivity k [W/(m*K)].

    Uses the recommended bounded-sigmoid parameterization from
    docs/mathematics/inverse_conductivity_formulation.md:
        k(theta_k) = k_min + (k_max - k_min) * sigmoid(theta_k)
        alpha(k)   = k / (rho * c_p)
    """

    def __init__(
        self,
        initial_k_w_mk: float = DEFAULT_INITIAL_K_W_MK,
        k_min: float = K_MIN_W_MK,
        k_max: float = K_MAX_W_MK,
    ) -> None:
        super().__init__()
        if not (k_min < initial_k_w_mk < k_max):
            raise ValueError(
                f"initial_k_w_mk={initial_k_w_mk} must lie strictly inside ({k_min}, {k_max})."
            )
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        p0 = (float(initial_k_w_mk) - self.k_min) / (self.k_max - self.k_min)
        init_theta = math.log(p0 / (1.0 - p0))
        self.theta_k = nn.Parameter(torch.tensor(init_theta, dtype=torch.float32))

    def forward(self) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.k_min + (self.k_max - self.k_min) * torch.sigmoid(self.theta_k)
        alpha = k / RHO_CP_FIXED
        return k, alpha


class InverseAeroTwinPINN(nn.Module):
    """3D transient heat PINN paired with trainable thermal conductivity k.

    Inputs to `forward(coords)` are normalized coordinates in [-1, 1]^4 with
    column order [x_hat, y_hat, z_hat, t_hat]. Output is dimensionless T_hat
    such that physical temperature is T_K = T_REF + DELTA_T * T_hat.
    """

    def __init__(
        self,
        base_model: nn.Module | None = None,
        *,
        initial_k_w_mk: float = DEFAULT_INITIAL_K_W_MK,
        k_min: float = K_MIN_W_MK,
        k_max: float = K_MAX_W_MK,
    ) -> None:
        super().__init__()
        self.field_model: nn.Module = base_model if base_model is not None else AeroTwinModel()
        self.conductivity = ConductivityParameter(
            initial_k_w_mk=initial_k_w_mk,
            k_min=k_min,
            k_max=k_max,
        )

    def get_k_and_alpha(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return current (k [W/(m*K)], alpha [m^2/s]) tensors."""
        return self.conductivity()

    def forward(self, normalized_coords: torch.Tensor) -> torch.Tensor:
        return self.field_model(normalized_coords)

    def predict_temperature_k(self, normalized_coords: torch.Tensor) -> torch.Tensor:
        """Return predicted absolute temperature in Kelvin [K]."""
        return T_REF + DELTA_T * self.forward(normalized_coords)


def compute_inverse_pde_residual_k_per_s(
    model: InverseAeroTwinPINN,
    normalized_coords: torch.Tensor,
) -> torch.Tensor:
    """Compute physical 3D transient heat PDE residual [K/s] using alpha(k).

    residual = dT/dt - alpha(k) * (d2T/dx2 + d2T/dy2 + d2T/dz2)
    """
    coords = normalized_coords.detach().clone().requires_grad_(True)
    t_hat = model(coords)
    temp_k = T_REF + DELTA_T * t_hat

    first = torch.autograd.grad(
        temp_k,
        coords,
        grad_outputs=torch.ones_like(temp_k),
        create_graph=True,
    )[0]
    t_x = first[:, 0:1]
    t_y = first[:, 1:2]
    t_z = first[:, 2:3]
    t_t = first[:, 3:4]

    t_xx = torch.autograd.grad(
        t_x,
        coords,
        grad_outputs=torch.ones_like(t_x),
        create_graph=True,
    )[0][:, 0:1]
    t_yy = torch.autograd.grad(
        t_y,
        coords,
        grad_outputs=torch.ones_like(t_y),
        create_graph=True,
    )[0][:, 1:2]
    t_zz = torch.autograd.grad(
        t_z,
        coords,
        grad_outputs=torch.ones_like(t_z),
        create_graph=True,
    )[0][:, 2:3]

    scale_x = 2.0 / DX
    scale_y = 2.0 / DY
    scale_z = 2.0 / DZ
    scale_t = 2.0 / DT

    _, alpha = model.get_k_and_alpha()

    return scale_t * t_t - alpha * (
        scale_x**2 * t_xx
        + scale_y**2 * t_yy
        + scale_z**2 * t_zz
    )


def train_inverse_pinn(
    sensor_coords: torch.Tensor,
    sensor_temps_k: torch.Tensor,
    collocation_coords: torch.Tensor,
    *,
    bc_coords: torch.Tensor | None = None,
    bc_temps_k: torch.Tensor | None = None,
    ic_coords: torch.Tensor | None = None,
    ic_temps_k: torch.Tensor | None = None,
    initial_k_w_mk: float = DEFAULT_INITIAL_K_W_MK,
    k_min: float = K_MIN_W_MK,
    k_max: float = K_MAX_W_MK,
    epochs: int = 50,
    lr_net: float = 1e-3,
    lr_k: float = 1e-2,
    w_sensor: float = 1.0,
    w_pde: float = 1.0,
    w_bc: float = 1.0,
    w_ic: float = 1.0,
    log_every: int = 1,
    coords_are_normalized: bool = True,
    model: InverseAeroTwinPINN | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Jointly train field weights and conductivity k on sensor + collocation data.

    Returns a dictionary aligned with `docs/api/inverse-problem-contract.md` and
    `scripts/eval/evaluate_inverse_k.py`, keeping all error categories separate.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, received {epochs}.")

    torch.manual_seed(seed)
    device = sensor_coords.device

    inv_model = (
        model
        if model is not None
        else InverseAeroTwinPINN(
            initial_k_w_mk=initial_k_w_mk,
            k_min=k_min,
            k_max=k_max,
        )
    ).to(device)

    def _prep_coords(tensor: torch.Tensor) -> torch.Tensor:
        t = tensor.to(device=device, dtype=torch.float32)
        return t if coords_are_normalized else normalize_coordinates(t)

    def _prep_temps(tensor: torch.Tensor) -> torch.Tensor:
        t = tensor.to(device=device, dtype=torch.float32)
        return t.view(-1, 1)

    s_coords = _prep_coords(sensor_coords)
    s_temps = _prep_temps(sensor_temps_k)
    c_coords = _prep_coords(collocation_coords)
    b_coords = _prep_coords(bc_coords) if bc_coords is not None and bc_temps_k is not None else None
    b_temps = _prep_temps(bc_temps_k) if bc_coords is not None and bc_temps_k is not None else None
    i_coords = _prep_coords(ic_coords) if ic_coords is not None and ic_temps_k is not None else None
    i_temps = _prep_temps(ic_temps_k) if ic_coords is not None and ic_temps_k is not None else None

    optimizer = torch.optim.Adam(
        [
            {"params": inv_model.field_model.parameters(), "lr": lr_net},
            {"params": inv_model.conductivity.parameters(), "lr": lr_k},
        ]
    )

    history: list[dict[str, float | int | None]] = []
    started = time.perf_counter()

    inv_model.train()
    for step in range(1, epochs + 1):
        optimizer.zero_grad()

        pred_s = inv_model.predict_temperature_k(s_coords)
        # Keep optimization terms dimensionless and comparable, following
        # docs/mathematics/inverse_conductivity_formulation.md §2.3.
        # Sensor temperatures are scaled by DELTA_T; the physical PDE
        # residual [K/s] is converted to tau * r / DELTA_T.
        sensor_mse = F.mse_loss(pred_s, s_temps)
        sensor_loss = sensor_mse / (DELTA_T**2)

        pde_res = compute_inverse_pde_residual_k_per_s(inv_model, c_coords)
        pde_residual_mse = torch.mean(pde_res**2)
        pde_loss = pde_residual_mse * (DT / DELTA_T) ** 2

        total_loss = w_sensor * sensor_loss + w_pde * pde_loss

        bc_error_val: float | None = None
        if b_coords is not None and b_temps is not None:
            pred_b = inv_model.predict_temperature_k(b_coords)
            bc_loss = F.mse_loss(pred_b, b_temps)
            total_loss = total_loss + w_bc * (bc_loss / (DELTA_T**2))
            bc_error_val = float(bc_loss.item())

        ic_error_val: float | None = None
        if i_coords is not None and i_temps is not None:
            pred_i = inv_model.predict_temperature_k(i_coords)
            ic_loss = F.mse_loss(pred_i, i_temps)
            total_loss = total_loss + w_ic * (ic_loss / (DELTA_T**2))
            ic_error_val = float(ic_loss.item())

        total_loss.backward()
        optimizer.step()

        if step == 1 or step % max(1, log_every) == 0 or step == epochs:
            k_val, alpha_val = inv_model.get_k_and_alpha()
            history.append(
                {
                    "step": step,
                    "k_hat": float(k_val.item()),
                    "k_estimate_w_mk": float(k_val.item()),
                    "alpha_estimate_m2_s": float(alpha_val.item()),
                    "sensor_mse": float(sensor_mse.item()),
                    "pde_residual_mse": float(pde_residual_mse.item()),
                    "bc_error": bc_error_val,
                    "ic_error": ic_error_val,
                    "total_loss": float(total_loss.item()),
                }
            )

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    final_entry = history[-1]

    return {
        "status": "completed",
        "recovered_parameters": {
            "thermal_conductivity": final_entry["k_estimate_w_mk"],
            "thermal_diffusivity": final_entry["alpha_estimate_m2_s"],
        },
        "fixed_parameters": {
            "density": RHO_FIXED_KG_M3,
            "specific_heat": C_P_FIXED_J_KGK,
        },
        "metrics": {
            "sensor_mse": final_entry["sensor_mse"],
            "pde_residual_mse": final_entry["pde_residual_mse"],
            "bc_error": final_entry["bc_error"],
            "ic_error": final_entry["ic_error"],
            "total_loss": final_entry["total_loss"],
        },
        "k_estimate_w_mk": final_entry["k_estimate_w_mk"],
        "alpha_estimate_m2_s": final_entry["alpha_estimate_m2_s"],
        "history": history,
        "elapsed_ms": elapsed_ms,
        "model": inv_model,
    }


def predict_multi_timestep(
    model: nn.Module,
    spatial_coords: torch.Tensor,
    timestamps_s: Sequence[float],
    *,
    batch_size: int = 1000,
    output_is_normalized: bool = True,
) -> dict[str, Any]:
    """Deterministic multi-timestep inference over physical (x, y, z) coordinates.

    Args:
        model: AeroTwinModel or InverseAeroTwinPINN operating on normalized [-1, 1]^4.
        spatial_coords: Tensor of shape (N, 3) in physical meters [x, y, z].
        timestamps_s: Discrete timestamps in seconds (each within [0, 10] s).
        batch_size: Maximum vertices per forward batch.
        output_is_normalized: If True, converts T_hat -> T_REF + DELTA_T * T_hat [K].

    Returns:
        Dictionary with per-timestep temperature arrays and overall min/max bounds.
    """
    if spatial_coords.ndim != 2 or spatial_coords.shape[1] != 3:
        raise ValueError(
            f"spatial_coords must have shape (N, 3), received {tuple(spatial_coords.shape)}."
        )
    if not timestamps_s:
        raise ValueError("timestamps_s must be non-empty.")

    device = next(model.parameters()).device if any(True for _ in model.parameters()) else spatial_coords.device
    xyz = spatial_coords.to(device=device, dtype=torch.float32)
    n_points = xyz.shape[0]
    step_size = max(1, int(batch_size))

    model.eval()
    frames: list[dict[str, Any]] = []
    global_min = float("inf")
    global_max = float("-inf")

    with torch.no_grad():
        for raw_t in timestamps_s:
            t_val = float(raw_t)
            if not math.isfinite(t_val) or t_val < 0.0 or t_val > 10.0:
                raise ValueError(f"Timestamp {t_val} s is outside valid window [0.0, 10.0] s.")

            t_col = torch.full((n_points, 1), t_val, dtype=torch.float32, device=device)
            raw_coords = torch.cat([xyz, t_col], dim=1)
            norm_coords = normalize_coordinates(raw_coords)

            preds_chunks: list[torch.Tensor] = []
            for start in range(0, n_points, step_size):
                end = min(start + step_size, n_points)
                out = model(norm_coords[start:end])
                if output_is_normalized:
                    out = T_REF + DELTA_T * out
                preds_chunks.append(out.squeeze(-1).cpu())

            temps = torch.cat(preds_chunks, dim=0)
            frame_min = float(temps.min().item())
            frame_max = float(temps.max().item())
            global_min = min(global_min, frame_min)
            global_max = max(global_max, frame_max)

            frames.append(
                {
                    "t_s": t_val,
                    "temperatures_k": temps,
                    "min_k": frame_min,
                    "max_k": frame_max,
                }
            )

    return {
        "timestamps_s": [float(t) for t in timestamps_s],
        "frames": frames,
        "min_k": global_min,
        "max_k": global_max,
        "point_count": n_points,
    }
