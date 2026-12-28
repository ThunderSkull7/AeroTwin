"""ASGI tests for the inverse API routes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app.inference.inverse_adapter import InversePINNAdapter
from backend.app.inference.inverse_worker import InverseExecutionTimeout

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

    def test_adapter_not_ready_returns_503_without_creating_job(self):
        class UnreadyAdapter:
            def status(self):
                return {"ready": False, "reason": "collocation source not configured"}

            def estimate(self, observations, config):
                raise AssertionError("Unready adapter must not execute")

        self.app.state.inverse_model_adapter = UnreadyAdapter()
        response = request_asgi(
            self.app, "POST", "/api/v1/inverse", json_body=self.payload
        )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["code"], "MODEL_UNAVAILABLE")
        self.assertEqual(self.repository.list_jobs(), [])

    def test_configured_adapter_completes_and_persists_inverse_job(self):
        class ReadyAdapter:
            def status(self):
                return {"ready": True, "mode": "real"}

            def estimate(self, observations, config):
                self.assertions = (observations, config)
                return {
                    "recovered_parameters": {
                        "thermal_conductivity": 11.4,
                        "thermal_diffusivity": 3.199865268830786e-6,
                    },
                    "metrics": {
                        "sensor_mse": 0.1,
                        "pde_residual_mse": 0.01,
                        "bc_error": None,
                        "ic_error": None,
                    },
                    "epochs_completed": 1000,
                    "model_mode": "real",
                }

        self.app.state.inverse_model_adapter = ReadyAdapter()
        response = request_asgi(
            self.app, "POST", "/api/v1/inverse", json_body=self.payload
        )
        self.assertEqual(response.status_code, 200)
        job = response.json()["job"]
        self.assertEqual(job["status"], "completed")
        self.assertAlmostEqual(
            job["result"]["recovered_parameters"]["thermal_conductivity"], 11.4
        )
        self.assertEqual(self.repository.get_job(job["job_id"])["status"], "completed")

    def test_real_adapter_routes_through_supervised_worker_contract(self):
        class Sampler:
            bundle_path = "/tmp/approved-collocation.npz"
            count = 128

        adapter = InversePINNAdapter(
            trainer=lambda *args, **kwargs: {},
            collocation_sampler=Sampler(),
            device="cpu",
        )
        self.app.state.inverse_model_adapter = adapter
        expected = {
            "recovered_parameters": {
                "thermal_conductivity": 11.4,
                "thermal_diffusivity": 3.199865268830786e-6,
            },
            "metrics": {
                "sensor_mse": 0.1,
                "pde_residual_mse": 0.01,
                "bc_error": None,
                "ic_error": None,
            },
            "epochs_completed": 10,
            "model_mode": "real",
        }
        with patch(
            "backend.app.api.inverse.run_isolated_inverse_estimate",
            return_value=expected,
        ) as worker:
            response = request_asgi(
                self.app, "POST", "/api/v1/inverse", json_body=self.payload
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["job"]["status"], "completed")
        worker.assert_called_once()
        args, kwargs = worker.call_args
        self.assertEqual(kwargs["collocation_path"], Sampler.bundle_path)
        self.assertEqual(kwargs["collocation_count"], 128)
        self.assertEqual(kwargs["device"], "cpu")
        self.assertEqual(kwargs["timeout_seconds"], 300)

    def test_worker_timeout_returns_gateway_timeout_and_persists_failure(self):
        class Sampler:
            bundle_path = "/tmp/approved-collocation.npz"
            count = 128

        adapter = InversePINNAdapter(
            trainer=lambda *args, **kwargs: {},
            collocation_sampler=Sampler(),
            device="cpu",
        )
        self.app.state.inverse_model_adapter = adapter
        with patch(
            "backend.app.api.inverse.run_isolated_inverse_estimate",
            side_effect=InverseExecutionTimeout("worker deadline exceeded"),
        ):
            response = request_asgi(
                self.app, "POST", "/api/v1/inverse", json_body=self.payload
            )

        self.assertEqual(response.status_code, 504)
        self.assertEqual(
            response.json()["error"]["code"], "INVERSE_EXECUTION_TIMEOUT"
        )
        jobs = self.repository.list_jobs()
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["status"], "failed")
        self.assertEqual(
            jobs[0]["error"]["code"], "INVERSE_EXECUTION_TIMEOUT"
        )

    def test_adapter_failure_is_persisted_as_failed_job(self):
        class FailingAdapter:
            def status(self):
                return {"ready": True}

            def estimate(self, observations, config):
                raise RuntimeError("training exploded")

        self.app.state.inverse_model_adapter = FailingAdapter()
        response = request_asgi(
            self.app, "POST", "/api/v1/inverse", json_body=self.payload
        )
        self.assertEqual(response.status_code, 500)
        jobs = self.repository.list_jobs()
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["status"], "failed")
        self.assertEqual(jobs[0]["error"]["code"], "INVERSE_EXECUTION_FAILED")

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
