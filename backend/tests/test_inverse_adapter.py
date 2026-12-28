"""Unit tests for the inverse adapter boundary without importing PyTorch."""
from __future__ import annotations

import math
import unittest

from backend.app.inference.inverse_adapter import (
    InverseAdapterBusy,
    InverseAdapterUnavailable,
    InversePINNAdapter,
    build_inverse_adapter,
)


class InversePINNAdapterTests(unittest.TestCase):
    def test_factory_keeps_inverse_disabled_by_default(self):
        adapter = build_inverse_adapter(
            enabled=False,
            collocation_path="data/collocation/sample_collocation.npz",
        )
        self.assertIsNone(adapter)

    def test_factory_builds_adapter_from_integrated_trainer_and_bundle(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch is not installed in this test environment")

        adapter = build_inverse_adapter(
            enabled=True,
            collocation_path="data/collocation/sample_collocation.npz",
        )
        self.assertIsNotNone(adapter)
        self.assertTrue(adapter.status()["ready"])

    def test_status_requires_trainer_and_geometry_sampler(self):
        adapter = InversePINNAdapter(
            trainer=lambda *args, **kwargs: {},
            collocation_sampler=None,
        )
        self.assertFalse(adapter.status()["ready"])

    def test_overlapping_training_request_is_rejected_without_waiting(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch is not installed in this test environment")

        adapter = InversePINNAdapter(
            trainer=lambda *args, **kwargs: {},
            collocation_sampler=lambda observations, *, device: [[-0.03, 0.015, 0.01, 2.5]],
        )
        adapter._training_lock.acquire()
        try:
            with self.assertRaises(InverseAdapterBusy):
                adapter.estimate(
                    [{"x": -0.03, "y": 0.015, "z": 0.01, "t": 2.5, "sensor_temperature": 850.0}],
                    {"initial_k": 20.0, "epochs": 1},
                )
        finally:
            adapter._training_lock.release()

    def test_unconfigured_adapter_refuses_execution(self):
        adapter = InversePINNAdapter(trainer=None, collocation_sampler=None)
        with self.assertRaises(InverseAdapterUnavailable):
            adapter.estimate([], {"initial_k": 20.0, "epochs": 10})

    def test_public_result_omits_live_model_and_history(self):
        result = InversePINNAdapter._public_result({
            "recovered_parameters": {
                "thermal_conductivity": 11.4,
                "thermal_diffusivity": 3.199865268830786e-6,
            },
            "metrics": {
                "sensor_mse": 0.2,
                "pde_residual_mse": 0.01,
                "bc_error": None,
                "ic_error": None,
            },
            "elapsed_ms": 12.5,
            "history": [{"step": 25, "k_hat": 11.4}],
            "model": object(),
        })
        self.assertEqual(result["recovered_parameters"]["thermal_conductivity"], 11.4)
        self.assertNotIn("model", result)
        self.assertNotIn("history", result)
        self.assertEqual(result["epochs_completed"], 25)

    def test_estimate_converts_physical_observations_and_calls_injected_trainer(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed in this test environment")

        captured = {}

        def sampler(observations, *, device):
            captured["sampler_device"] = device
            return [[-0.03, 0.015, 0.01, 2.5]]

        def trainer(sensor_coords, sensor_temps, collocation_coords, **kwargs):
            captured["sensor_coords"] = sensor_coords.detach().cpu()
            captured["sensor_temps"] = sensor_temps.detach().cpu()
            captured["collocation_coords"] = collocation_coords.detach().cpu()
            captured["kwargs"] = kwargs
            return {
                "recovered_parameters": {
                    "thermal_conductivity": 11.4,
                    "thermal_diffusivity": 3.199865268830786e-6,
                },
                "metrics": {
                    "sensor_mse": 0.2,
                    "pde_residual_mse": 0.01,
                    "bc_error": None,
                    "ic_error": None,
                },
                "elapsed_ms": 5.0,
                "history": [{"step": 3}],
                "model": object(),
            }

        adapter = InversePINNAdapter(
            trainer=trainer,
            collocation_sampler=sampler,
            device="cpu",
        )
        result = adapter.estimate(
            [{
                "sensor_id": "sensor_001",
                "x": -0.03,
                "y": 0.015,
                "z": 0.01,
                "t": 2.5,
                "sensor_temperature": 850.0,
            }],
            {"initial_k": 20.0, "epochs": 3},
        )

        self.assertEqual(captured["sampler_device"], "cpu")
        self.assertEqual(captured["sensor_coords"].shape, (1, 4))
        self.assertEqual(captured["sensor_temps"].shape, (1,))
        self.assertEqual(captured["collocation_coords"].shape, (1, 4))
        self.assertEqual(captured["kwargs"]["coords_are_normalized"], False)
        self.assertEqual(captured["kwargs"]["epochs"], 3)
        self.assertEqual(result["recovered_parameters"]["thermal_conductivity"], 11.4)
        self.assertNotIn("model", result)

    def test_public_result_rejects_non_finite_metrics(self):
        raw = {
            "recovered_parameters": {
                "thermal_conductivity": 11.4,
                "thermal_diffusivity": 1e-6,
            },
            "metrics": {
                "sensor_mse": math.nan,
                "pde_residual_mse": 0.01,
                "bc_error": None,
                "ic_error": None,
            },
            "elapsed_ms": 1.0,
            "history": [{"step": 1}],
        }
        with self.assertRaises(ValueError):
            InversePINNAdapter._public_result(raw)

    def test_public_result_rejects_conductivity_outside_trainable_bounds(self):
        raw = {
            "recovered_parameters": {
                "thermal_conductivity": 40.0,
                "thermal_diffusivity": 1e-6,
            },
            "metrics": {
                "sensor_mse": 0.1,
                "pde_residual_mse": 0.01,
                "bc_error": None,
                "ic_error": None,
            },
            "elapsed_ms": 1.0,
            "history": [{"step": 1}],
        }
        with self.assertRaises(ValueError):
            InversePINNAdapter._public_result(raw)


if __name__ == "__main__":
    unittest.main()
