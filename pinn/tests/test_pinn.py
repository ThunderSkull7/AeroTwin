"""Focused unit tests for AeroTwin PINN model shapes, derivatives, and PDE residual."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn as nn

from models.pinn_model import AeroTwinPINN, BasicHeatNN
from physics.heat_equation import PhysicsConfig, make_deepxde_pde
from pinn.model import AeroTwinModel
import pinn.pinn as pinn_pipeline
from pinn.training.losses import (
    ALPHA,
    DELTA_T,
    DT,
    DX,
    DY,
    DZ,
    T_REF,
    calculate_physics_residual,
)


def analytical_temperature(coordinates: torch.Tensor) -> torch.Tensor:
    """Exact separable 3D transient heat-equation solution in normalized units."""
    x_hat = coordinates[:, 0:1]
    y_hat = coordinates[:, 1:2]
    z_hat = coordinates[:, 2:3]
    t_hat = coordinates[:, 3:4]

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


class _QuadraticTestModel(nn.Module):
    """Deterministic model f(x_hat, y_hat, z_hat, t_hat) = t_hat + x_hat^2."""

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        x_hat = coordinates[:, 0:1]
        t_hat = coordinates[:, 3:4]
        return t_hat + x_hat**2


class _AnalyticalModel(nn.Module):
    """Wraps analytical_temperature to verify PDE residual sign and scaling."""

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        return analytical_temperature(coordinates)


class PinnModelAndResidualTests(unittest.TestCase):
    def test_aerotwin_model_input_output_shapes(self) -> None:
        model = AeroTwinModel()
        coords = torch.zeros((7, 4), dtype=torch.float32)
        out = model(coords)
        self.assertEqual(tuple(out.shape), (7, 1))
        self.assertTrue(torch.isfinite(out).all())

    def test_first_and_second_derivatives(self) -> None:
        model = _QuadraticTestModel()
        coords = torch.tensor(
            [[0.5, -0.25, 0.1, 0.4], [-0.3, 0.2, -0.4, -0.5]],
            dtype=torch.float32,
            requires_grad=True,
        )
        out = model(coords)
        first = torch.autograd.grad(
            out,
            coords,
            grad_outputs=torch.ones_like(out),
            create_graph=True,
        )[0]

        # d/dx(t + x^2) = 2x, d/dy = 0, d/dz = 0, d/dt = 1
        torch.testing.assert_close(first[:, 0:1], 2.0 * coords[:, 0:1])
        torch.testing.assert_close(first[:, 1:2], torch.zeros_like(first[:, 1:2]))
        torch.testing.assert_close(first[:, 2:3], torch.zeros_like(first[:, 2:3]))
        torch.testing.assert_close(first[:, 3:4], torch.ones_like(first[:, 3:4]))

        second_x = torch.autograd.grad(
            first[:, 0:1],
            coords,
            grad_outputs=torch.ones_like(first[:, 0:1]),
            create_graph=True,
        )[0][:, 0:1]
        torch.testing.assert_close(second_x, torch.full_like(second_x, 2.0))

    def test_calculate_physics_residual_matches_pde_sign_and_scaling(self) -> None:
        model = _QuadraticTestModel()
        coords = torch.tensor([[0.2, 0.0, -0.1, 0.3]], dtype=torch.float32)
        residual = calculate_physics_residual(model, coords)

        expected_value = (2.0 / DT) * 1.0 - ALPHA * ((2.0 / DX) ** 2) * 2.0
        expected = torch.full((1, 1), expected_value, dtype=torch.float32)
        torch.testing.assert_close(residual, expected, rtol=1e-5, atol=1e-6)

    def test_analytical_solution_satisfies_zero_pde_residual(self) -> None:
        model = _AnalyticalModel()
        coords = torch.tensor(
            [[-0.4, 0.1, 0.2, -0.5], [0.0, 0.0, 0.0, 0.0], [0.3, -0.2, 0.4, 0.6]],
            dtype=torch.float32,
        )
        residual = calculate_physics_residual(model, coords)
        torch.testing.assert_close(
            residual,
            torch.zeros_like(residual),
            rtol=1e-4,
            atol=1e-5,
        )

    def test_pinn_pipeline_imports_and_deepxde_pde_residual(self) -> None:
        cfg = PhysicsConfig()
        self.assertTrue(callable(pinn_pipeline.train_week1_baseline))
        self.assertTrue(callable(pinn_pipeline.train_week2_pinn))

        for cls in (BasicHeatNN, AeroTwinPINN):
            net = cls(bounds=cfg.bounds, hidden_layers=(16, 16), input_dim=4)
            x = torch.tensor(
                [[-0.03, 0.015, 0.01, 2.0], [-0.02, 0.02, 0.005, 5.0]],
                dtype=torch.float32,
                requires_grad=True,
            )
            y = net(x)
            self.assertEqual(tuple(y.shape), (2, 1))
            self.assertTrue(torch.isfinite(y).all())

            pde_fn = make_deepxde_pde(cfg)
            res = pde_fn(x, y)
            self.assertEqual(tuple(res.shape), (2, 1))
            self.assertTrue(torch.isfinite(res).all())
