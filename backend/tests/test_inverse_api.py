"""ASGI tests for the inverse API routes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.db.database import Database
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi


class InverseApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temp_dir.name) / "inverse_api.db")
        self.app = create_app(
            Settings(environment="test", log_level="WARNING"),
            database=self.database,
        )
        self.repository = self.app.state.inverse_job_repository
        self.payload = {
            "observations": [
                {
                    "sensor_id": "sensor_001",
                    "x": -0.03,
                    "y": 0.015,
                    "z": 0.01,
                    "t": 2.5,
                    "sensor_temperature": 850.0,
                }
            ],
            "config": {"initial_k": 20.0, "epochs": 1000},
        }

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_submit_valid_request_reports_model_unavailable_until_adapter_exists(self):
        response = request_asgi(
            self.app, "POST", "/api/v1/inverse", json_body=self.payload
        )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "MODEL_UNAVAILABLE")
        self.assertEqual(self.repository.list_jobs(), [])

    def test_submit_malformed_json_returns_bad_request(self):
        nested_json = b"[" * 1100 + b"]" * 1100
        for body in (b"{invalid-json", b"\xff\xfe", nested_json):
            with self.subTest(body=body):
                response = request_asgi(
                    self.app, "POST", "/api/v1/inverse", raw_body=body
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["code"], "BAD_REQUEST")

    def test_configured_adapter_is_not_called_before_interface_is_defined(self):
        class UnexpectedAdapter:
            def __getattr__(self, name):
                raise AssertionError(f"Unexpected adapter method access: {name}")

        self.app.state.inverse_model_adapter = UnexpectedAdapter()
        response = request_asgi(
            self.app, "POST", "/api/v1/inverse", json_body=self.payload
        )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "MODEL_UNAVAILABLE")
        self.assertIn("execution interface", response.json()["error"]["message"])
        self.assertEqual(self.repository.list_jobs(), [])

    def test_submit_invalid_request_returns_validation_error(self):
        payload = {**self.payload, "unexpected": True}
        response = request_asgi(
            self.app, "POST", "/api/v1/inverse", json_body=payload
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "VALIDATION_ERROR")

    def test_non_object_json_returns_validation_error(self):
        for payload in (None, [], "not-an-object", 42):
            with self.subTest(payload=payload):
                response = request_asgi(
                    self.app, "POST", "/api/v1/inverse", json_body=payload
                )
                self.assertEqual(response.status_code, 422)
                self.assertEqual(
                    response.json()["error"]["code"], "VALIDATION_ERROR"
                )

    def test_non_finite_json_constant_returns_validation_error(self):
        body = (
            b'{"observations":[{"sensor_id":"sensor_001","x":-0.03,'
            b'"y":0.015,"z":0.01,"t":2.5,"sensor_temperature":NaN}],'
            b'"config":{"initial_k":20.0,"epochs":1000}}'
        )
        response = request_asgi(
            self.app, "POST", "/api/v1/inverse", raw_body=body
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "VALIDATION_ERROR")

    def test_oversized_numeric_value_returns_validation_error(self):
        payload = {
            **self.payload,
            "observations": [
                {
                    **self.payload["observations"][0],
                    "sensor_temperature": 10**400,
                }
            ],
        }
        response = request_asgi(
            self.app, "POST", "/api/v1/inverse", json_body=payload
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "VALIDATION_ERROR")

    def test_list_inverse_jobs(self):
        created = self.repository.create_job(self.payload)
        response = request_asgi(self.app, "GET", "/api/v1/inverse/jobs")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 1)
        self.assertEqual(response.json()["jobs"][0]["job_id"], created["job_id"])

    def test_get_inverse_job(self):
        created = self.repository.create_job(self.payload)
        response = request_asgi(
            self.app, "GET", f"/api/v1/inverse/jobs/{created['job_id']}"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["job"]["job_id"], created["job_id"])

    def test_missing_inverse_job_returns_404(self):
        response = request_asgi(
            self.app, "GET", "/api/v1/inverse/jobs/inverse_missing"
        )
        self.assertEqual(response.status_code, 404)

    def test_invalid_list_limit_returns_400(self):
        for value in ("0", "101", "not-an-integer"):
            with self.subTest(limit=value):
                response = request_asgi(
                    self.app, "GET", f"/api/v1/inverse/jobs?limit={value}"
                )
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"]["code"], "BAD_REQUEST")


if __name__ == "__main__":
    unittest.main()
