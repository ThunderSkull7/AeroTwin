"""Week 4 Day 25 regression tests for device helpers, chunked PDE loss, and checkpoint accuracy."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from pinn.inverse import InverseAeroTwinPINN
from pinn.model import AeroTwinModel
from pinn.training.device import (
    VramSafeConfig,
    chunked_pde_residual_loss,
    get_hardware_profile,
    get_peak_memory_mb,
    release_device_cache,
    select_device,
)
from pinn.training.losses import DELTA_T, T_REF, pde_residual_loss

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = REPO_ROOT / "pinn" / "models" / "aerotwin_physical_benchmark.pth"
FROZEN_NPZ = REPO_ROOT / "data" / "benchmarks" / "frozen_validation_sets.npz"


class Day25RegressionTests(unittest.TestCase):
    def test_device_selection_and_cpu_safety(self) -> None:
        cpu = select_device("cpu")
        self.assertEqual(cpu.type, "cpu")
        auto = select_device("auto")
        self.assertIn(auto.type, ("cpu", "cuda"))

        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                select_device("cuda")

        cfg = VramSafeConfig.for_device("cpu", use_amp=True, collocation_chunk_size=128)
        self.assertFalse(cfg.use_amp)
        self.assertIsNone(cfg.create_grad_scaler())
        profile = get_hardware_profile(cpu)
        self.assertIn("torch_version", profile)
        self.assertEqual(profile["vram_budget_gb"], 6.0)
        mem = get_peak_memory_mb(cpu)
        self.assertIsNone(mem["peak_vram_allocated_mb"])
        release_device_cache(cpu)  # must be safe no-op

    def test_chunked_pde_residual_loss_matches_unchunked(self) -> None:
        torch.manual_seed(7)
        model = AeroTwinModel()
        coords = torch.rand(130, 4, dtype=torch.float32) * 2.0 - 1.0

        full = pde_residual_loss(model, coords)
        full.backward()
        full_grads = {
            name: None if param.grad is None else param.grad.detach().clone()
            for name, param in model.named_parameters()
        }
        model.zero_grad()

        chunked = chunked_pde_residual_loss(model, coords, chunk_size=32)
        self.assertTrue(torch.allclose(full, chunked, atol=1e-6, rtol=1e-5))

        chunked.backward()
        for name, param in model.named_parameters():
            expected = full_grads[name]
            if expected is None:
                # Output bias vanishes under spatial/temporal differentiation.
                self.assertEqual(name, "network.6.bias")
                self.assertIsNone(param.grad)
            else:
                self.assertIsNotNone(param.grad)
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertTrue(torch.allclose(expected, param.grad, atol=1e-6, rtol=1e-5))

    def test_active_checkpoint_accuracy_and_bounds_regression(self) -> None:
        ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
        model = AeroTwinModel()
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.eval()

        frozen = np.load(FROZEN_NPZ)
        x_grid = torch.tensor(frozen["X_val_grid_hat"], dtype=torch.float32)
        t_exact = torch.tensor(frozen["T_val_grid_exact"], dtype=torch.float32)

        with torch.inference_mode():
            pred_1 = T_REF + DELTA_T * model(x_grid)
            pred_2 = T_REF + DELTA_T * model(x_grid)

        self.assertTrue(torch.equal(pred_1, pred_2))
        self.assertTrue(torch.isfinite(pred_1).all())
        self.assertGreaterEqual(float(pred_1.min().item()), 300.0)
        self.assertLessEqual(float(pred_1.max().item()), 1300.0)

        mae_k = float(torch.mean(torch.abs(pred_1 - t_exact)).item())
        self.assertLess(mae_k, 5.0)

    def test_inverse_model_determinism_under_seed(self) -> None:
        coords = torch.rand(16, 4, dtype=torch.float32) * 2.0 - 1.0

        torch.manual_seed(123)
        m1 = InverseAeroTwinPINN()
        y1 = m1.predict_temperature_k(coords)

        torch.manual_seed(123)
        m2 = InverseAeroTwinPINN()
        y2 = m2.predict_temperature_k(coords)

        self.assertTrue(torch.equal(y1, y2))
        self.assertTrue(torch.isfinite(y1).all())


if __name__ == "__main__":
    unittest.main()
