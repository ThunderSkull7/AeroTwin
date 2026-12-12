"""Focused unit tests for AeroTwin PINN model shapes, derivatives, and PDE residual."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from pinn.model import AeroTwinModel
from pinn.pinn import (
    ALPHA,
    DT,
    DX,
    analytical_temperature,
    calculate_physics_residual,
)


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
