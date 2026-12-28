"""Production data-route safety guard tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.db.database import Database
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi


class ProductionDataAccessGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temp_dir.name) / "production_guard.db")
        self.app = create_app(
            Settings(environment="production", log_level="WARNING"),
            database=self.database,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_blocks_all_data_bearing_route_families_in_production(self) -> None:
        requests = (
            ("POST", "/api/v1/runs"),
            ("GET", "/api/v1/runs"),
            ("GET", "/api/v1/runs/1"),
            ("POST", "/api/v1/inverse"),
            ("GET", "/api/v1/inverse/jobs"),
            ("GET", "/api/v1/inverse/jobs/inverse_example"),
        )
        for method, path in requests:
            with self.subTest(method=method, path=path):
                response = request_asgi(self.app, method, path, json_body={})
                self.assertEqual(response.status_code, 503)
                self.assertEqual(
                    response.json()["error"]["code"],
                    "AUTHENTICATION_NOT_CONFIGURED",
                )
                self.assertEqual(response.headers.get("cache-control"), "no-store")


    def test_production_requires_bearer_token_when_oidc_is_configured(self) -> None:
        app = create_app(
            Settings(
                environment="production",
                log_level="WARNING",
                oidc_issuer="https://identity.example.test/",
                oidc_audience="aerotwin-api",
                oidc_jwks_url="https://identity.example.test/.well-known/jwks.json",
                oidc_tenant_claim="tenant_id",
            ),
            database=self.database,
        )
        response = request_asgi(app, "GET", "/api/v1/runs")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["error"]["code"], "AUTHENTICATION_REQUIRED")
        self.assertEqual(response.headers.get("cache-control"), "no-store")

    def test_health_and_prediction_routes_are_not_blocked_by_data_guard(self) -> None:
        response = request_asgi(self.app, "GET", "/health")
        self.assertNotEqual(response.status_code, 503)
        self.assertNotEqual(
            response.json().get("error", {}).get("code"),
            "AUTHENTICATION_NOT_CONFIGURED",
        )


if __name__ == "__main__":
    unittest.main()
