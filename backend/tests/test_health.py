"""Tests for the backend ASGI entrypoint and /health endpoint."""

from __future__ import annotations

import unittest

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi


class HealthEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app(
            Settings(
                environment="test",
                backend_host="127.0.0.1",
                backend_port=8000,
                log_level="WARNING",
            )
        )

    def test_health_returns_ok_and_model_state(self) -> None:
        response = request_asgi(self.app, "GET", "/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["service"], "aerotwin-backend")
        self.assertEqual(payload["version"], "0.1.0")
        self.assertEqual(payload["environment"], "test")
        self.assertEqual(
            payload["model"],
            {
                "state": "not_loaded",
                "mode": "mock",
                "checkpoint": None,
                "device": "cpu",
                "version": None,
            },
        )

    def test_health_includes_cors_header_for_allowed_origin(self) -> None:
        response = request_asgi(
            self.app,
            "GET",
            "/health",
            headers={"Origin": "http://localhost:5173"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers.get("access-control-allow-origin"),
            "http://localhost:5173",
        )

    def test_post_health_returns_json_method_not_allowed(self) -> None:
        response = request_asgi(self.app, "POST", "/health")
        self.assertEqual(response.status_code, 405)
        payload = response.json()
        self.assertEqual(payload["error"]["code"], "METHOD_NOT_ALLOWED")

    def test_unknown_route_returns_json_not_found(self) -> None:
        response = request_asgi(self.app, "GET", "/does-not-exist")
        self.assertEqual(response.status_code, 404)
        payload = response.json()
        self.assertEqual(payload["error"]["code"], "NOT_FOUND")

    def test_health_stays_online_when_configured_model_missing(self) -> None:
        app_with_missing_model = create_app(
            Settings(
                environment="test",
                model_path="models/missing_heat_pinn.pth",
                allow_mock_fallback=False,
            )
        )
        response = request_asgi(app_with_missing_model, "GET", "/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["model"]["state"], "failed")
        self.assertEqual(payload["model"]["mode"], "unavailable")
        self.assertEqual(payload["model"]["checkpoint"], "missing_heat_pinn.pth")
        self.assertIsNone(payload["model"]["version"])
        self.assertIn("error", payload["model"])


if __name__ == "__main__":
    unittest.main()


class HealthLoadedModelVersionTests(unittest.TestCase):
    def test_health_reports_model_version_when_real_model_loaded(self) -> None:
        app = create_app(
            Settings(
                environment="test",
                model_path="pinn/models/aerotwin_physical_benchmark.pth",
                allow_mock_fallback=False,
            )
        )
        response = request_asgi(app, "GET", "/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["version"], "0.1.0")
        self.assertEqual(payload["model"]["state"], "ready")
        self.assertEqual(payload["model"]["mode"], "real")
        self.assertEqual(payload["model"]["version"], "physical-benchmark-v2")
