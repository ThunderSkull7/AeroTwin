"""Fast unit tests for InverseAeroTwinPINN, train_inverse_pinn, and multi-timestep inference."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pinn.inverse import (
    C_P_FIXED_J_KGK,
    K_MAX_W_MK,
    K_MIN_W_MK,
    RHO_FIXED_KG_M3,
    InverseAeroTwinPINN,
    compute_inverse_pde_residual_k_per_s,
    predict_multi_timestep,
    train_inverse_pinn,
)
from pinn.model import AeroTwinModel


class InversePinnTests(unittest.TestCase):
    def test_inverse_model_forward_positivity_and_k_gradient(self) -> None:
        torch.manual_seed(0)
        model = InverseAeroTwinPINN(initial_k_w_mk=20.0)
        coords = torch.tensor(
            [[-0.3, 0.2, 0.1, -0.4], [0.1, -0.2, 0.3, 0.2], [0.4, 0.0, -0.3, 0.5]],
            dtype=torch.float32,
        )

        out = model(coords)
        self.assertEqual(tuple(out.shape), (3, 1))
        self.assertTrue(torch.isfinite(out).all())

        k_val, alpha_val = model.get_k_and_alpha()
        self.assertGreater(k_val.item(), K_MIN_W_MK)
        self.assertLess(k_val.item(), K_MAX_W_MK)
        self.assertAlmostEqual(
            alpha_val.item(),
            k_val.item() / (RHO_FIXED_KG_M3 * C_P_FIXED_J_KGK),
            places=12,
        )

        residual = compute_inverse_pde_residual_k_per_s(model, coords)
        loss = torch.mean(residual**2)
        loss.backward()

        grad_theta = model.conductivity.theta_k.grad
        self.assertIsNotNone(grad_theta)
        self.assertTrue(torch.isfinite(grad_theta))
        self.assertNotEqual(grad_theta.item(), 0.0)

    def test_train_inverse_pinn_smoke_returns_separate_metrics(self) -> None:
        npz = np.load("data/sensors/sensors_clean.npz")
        sensor_coords = torch.tensor(npz["X_obs_hat"][:16], dtype=torch.float32)
        sensor_temps_k = torch.tensor(npz["T_obs"][:16], dtype=torch.float32)
        collocation_coords = sensor_coords.clone()

        result = train_inverse_pinn(
            sensor_coords,
            sensor_temps_k,
            collocation_coords,
            bc_coords=sensor_coords[:4],
            bc_temps_k=sensor_temps_k[:4],
            ic_coords=sensor_coords[:4],
            ic_temps_k=sensor_temps_k[:4],
            initial_k_w_mk=20.0,
            epochs=6,
            log_every=2,
            seed=42,
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["fixed_parameters"]["density"], RHO_FIXED_KG_M3)
        self.assertEqual(result["fixed_parameters"]["specific_heat"], C_P_FIXED_J_KGK)
        self.assertGreater(result["recovered_parameters"]["thermal_conductivity"], K_MIN_W_MK)
        self.assertLess(result["recovered_parameters"]["thermal_conductivity"], K_MAX_W_MK)
        self.assertGreaterEqual(result["elapsed_ms"], 0.0)
        self.assertGreaterEqual(len(result["history"]), 3)

        metrics = result["metrics"]
        for key in ("sensor_mse", "pde_residual_mse", "bc_error", "ic_error", "total_loss"):
            self.assertIn(key, metrics)
            self.assertIsNotNone(metrics[key])
            self.assertTrue(np.isfinite(metrics[key]))

        last_hist = result["history"][-1]
        for key in ("step", "k_hat", "k_estimate_w_mk", "alpha_estimate_m2_s", "sensor_mse", "pde_residual_mse", "total_loss"):
            self.assertIn(key, last_hist)

    def test_predict_multi_timestep_shapes_and_bounds(self) -> None:
        model = AeroTwinModel()
        spatial = torch.tensor(
            [
                [-0.0344535, 0.0166528, 0.0094737],
                [-0.0200000, 0.0150000, 0.0100000],
                [-0.0500000, 0.0100000, 0.0050000],
                [-0.0100000, 0.0200000, 0.0150000],
            ],
            dtype=torch.float32,
        )

        out = predict_multi_timestep(model, spatial, [0.0, 5.0, 10.0], batch_size=2)
        self.assertEqual(out["point_count"], 4)
        self.assertEqual(out["timestamps_s"], [0.0, 5.0, 10.0])
        self.assertEqual(len(out["frames"]), 3)
        self.assertTrue(np.isfinite(out["min_k"]))
        self.assertTrue(np.isfinite(out["max_k"]))
        self.assertLessEqual(out["min_k"], out["max_k"])

        for frame in out["frames"]:
            self.assertEqual(tuple(frame["temperatures_k"].shape), (4,))
            self.assertTrue(torch.isfinite(frame["temperatures_k"]).all())
            self.assertLessEqual(frame["min_k"], frame["max_k"])


if __name__ == "__main__":
    unittest.main()
