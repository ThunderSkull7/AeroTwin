"""Unit tests for AeroTwin PINN loss terms and analytical PDE residual."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn as nn

from pinn.model import AeroTwinModel
from pinn.training.losses import (
    ALPHA,
    DELTA_T,
    DT,
    DX,
    DY,
    DZ,
    T_REF,
    bc_loss,
    calculate_physics_residual,
    data_loss,
    ic_loss,
    normalize_coordinates,
    pde_residual_loss,
    weighted_total_loss,
)


class _AnalyticalHeatModel(nn.Module):
    """Exact separable 3D transient heat-equation solution."""

    def forward(self, normalized_coordinates: torch.Tensor) -> torch.Tensor:
        x_hat = normalized_coordinates[:, 0:1]
        y_hat = normalized_coordinates[:, 1:2]
        z_hat = normalized_coordinates[:, 2:3]
        t_hat = normalized_coordinates[:, 3:4]

        x_unit = (x_hat + 1.0) / 2.0
        y_unit = (y_hat + 1.0) / 2.0
        z_unit = (z_hat + 1.0) / 2.0
        physical_time = (t_hat + 1.0) * DT / 2.0

        decay_rate = ALPHA * math.pi**2 * ((1.0 / DX**2) + (1.0 / DY**2) + (1.0 / DZ**2))
        decay = torch.exp(-decay_rate * physical_time)
        temp_k = T_REF + 250.0 * decay * (
            torch.sin(math.pi * x_unit)
            * torch.sin(math.pi * y_unit)
            * torch.sin(math.pi * z_unit)
        )
        return (temp_k - T_REF) / DELTA_T


class PinnLossTests(unittest.TestCase):
    def test_data_loss_on_synthetic_benchmark(self) -> None:
        npz = np.load("data/synthetic/benchmark_3d_heat.npz")
        norm_x = torch.tensor(npz["X_hat"][:16], dtype=torch.float32)
        target_t_hat = torch.tensor(npz["T_hat"][:16], dtype=torch.float32)

        model = AeroTwinModel()
        loss = data_loss(model, norm_x, target_t_hat)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_pde_residual_loss_against_analytical_solution(self) -> None:
        coords = torch.tensor(
            [[-0.4, 0.1, 0.2, -0.5], [0.0, 0.0, 0.0, 0.0], [0.3, -0.2, 0.4, 0.6]],
            dtype=torch.float32,
        )
        analytical_model = _AnalyticalHeatModel()
        residual = calculate_physics_residual(analytical_model, coords)
        torch.testing.assert_close(residual, torch.zeros_like(residual), rtol=1e-4, atol=1e-5)
        self.assertLess(pde_residual_loss(analytical_model, coords).item(), 1e-8)

    def test_bc_ic_and_weighted_total_loss(self) -> None:
        coords = torch.tensor(
            [[-0.2, 0.1, 0.0, -1.0], [0.2, -0.1, 0.3, 0.0]],
            dtype=torch.float32,
        )
        mlp = AeroTwinModel()
        targets = torch.zeros((2, 1), dtype=torch.float32)

        self.assertTrue(torch.isfinite(bc_loss(mlp, coords, targets)))
        self.assertTrue(torch.isfinite(ic_loss(mlp, coords, targets)))

        losses = weighted_total_loss(
            mlp,
            data_batch=(coords, targets),
            pde_coords=coords,
            bc_batch=(coords, targets),
            ic_batch=(coords, targets),
            weights={"w_data": 2.0, "w_pde": 0.5, "w_bc": 1.5, "w_ic": 1.0},
        )
        expected_total = (
            2.0 * losses["L_data"]
            + 0.5 * losses["L_pde"]
            + 1.5 * losses["L_bc"]
            + 1.0 * losses["L_ic"]
        )
        torch.testing.assert_close(losses["total"], expected_total)
