"""Tests for the additive POST /api/v1/inverse/estimate endpoint."""

from __future__ import annotations

import unittest

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi


class InverseApiTests(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings(allow_mock_fallback=False, model_device="cpu")
        self.app = create_app(settings=settings)

    def _sample_observations(self) -> list[dict[str, float]]:
        return [
            {"x": -0.034, "y": 0.017, "z": 0.01, "t": 0.0, "temperature_k": 1030.0},
            {"x": -0.034, "y": 0.017, "z": 0.01, "t": 5.0, "temperature_k": 960.0},
            {"x": -0.025, "y": 0.012, "z": 0.008, "t": 2.0, "temperature_k": 910.0},
            {"x": -0.045, "y": 0.022, "z": 0.012, "t": 8.0, "temperature_k": 865.0},
        ]

    def test_valid_inverse_request_returns_separated_metrics(self) -> None:
        resp = request_asgi(
            self.app,
            "POST",
            "/api/v1/inverse/estimate",
            json_body={
                "observations": self._sample_observations(),
                "initial_k_w_mk": 20.0,
                "epochs": 3,
                "seed": 42,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "success")
        self.assertEqual(body["benchmark_label"], "analytical_heat_benchmark_not_cfd")
        self.assertEqual(body["observation_count"], 4)
        self.assertEqual(body["epochs_completed"], 3)
        self.assertGreater(body["k_hat_w_mk"], 5.0)
        self.assertLess(body["k_hat_w_mk"], 40.0)
        self.assertEqual(body["k_reference_w_mk"], 11.4)
        self.assertIn("sensor_mse_k2", body["metrics"])
        self.assertIn("pde_residual_mse_k2_s2", body["metrics"])
        self.assertIn("total_loss", body["metrics"])

    def test_invalid_payloads_return_400_or_422_without_stack_traces(self) -> None:
        empty = request_asgi(
            self.app,
            "POST",
            "/api/v1/inverse/estimate",
            json_body={"observations": []},
        )
        self.assertEqual(empty.status_code, 422)
        self.assertEqual(empty.json()["error"]["code"], "VALIDATION_ERROR")

        bad_coord = request_asgi(
            self.app,
            "POST",
            "/api/v1/inverse/estimate",
            json_body={
                "observations": [
                    {"x": 10.0, "y": 0.01, "z": 0.01, "t": 1.0, "temperature_k": 900.0}
                ]
            },
        )
        self.assertEqual(bad_coord.status_code, 422)

        bad_k = request_asgi(
            self.app,
            "POST",
            "/api/v1/inverse/estimate",
            json_body={"observations": self._sample_observations(), "initial_k_w_mk": 50.0},
        )
        self.assertEqual(bad_k.status_code, 422)

        bad_epochs = request_asgi(
            self.app,
            "POST",
            "/api/v1/inverse/estimate",
            json_body={"observations": self._sample_observations(), "epochs": 500},
        )
        self.assertEqual(bad_epochs.status_code, 422)


if __name__ == "__main__":
    unittest.main()
