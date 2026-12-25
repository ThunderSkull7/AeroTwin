"""Tests for simulation history and SQLite persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.app.core.config import Settings
from backend.app.db.database import Database
from backend.app.db.repository import RunRepository
from backend.app.main import create_app
from backend.tests.asgi_client import request_asgi


class SimulationRunTests(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        database_path = Path(self.temp_dir.name) / "test_aerotwin.db"

        self.repository = RunRepository(Database(database_path))

        self.app = create_app(
            Settings(
                environment="test",
                log_level="WARNING",
            )
        )
        self.app.state.run_repository = self.repository

        self.payload = {
            "label": "Day 9 test simulation",
            "status": "completed",
            "coordinates": [
                {"x": -0.033, "y": 0.018, "z": 0.01, "t": 5.0}
            ],
            "predictions": [
                {"temperature_k": 971.043}
            ],
            "model": {
                "mode": "real",
                "checkpoint": "aerotwin_physical_benchmark.pth",
                "version": "2",
            },
            "duration_ms": 125.5,
        }

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_create_run(self) -> None:
        response = request_asgi(
            self.app,
            "POST",
            "/api/v1/runs",
            json_body=self.payload,
        )

        self.assertEqual(response.status_code, 201)

        saved = response.json()["run"]
        self.assertEqual(saved["label"], "Day 9 test simulation")
        self.assertEqual(saved["status"], "completed")
        self.assertEqual(saved["model"]["mode"], "real")

    def test_list_runs(self) -> None:
        request_asgi(
            self.app,
            "POST",
            "/api/v1/runs",
            json_body=self.payload,
        )

        response = request_asgi(
            self.app,
            "GET",
            "/api/v1/runs",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["count"], 1)

    def test_get_run(self) -> None:
        create_response = request_asgi(
            self.app,
            "POST",
            "/api/v1/runs",
            json_body=self.payload,
        )

        run_id = create_response.json()["run"]["id"]

        response = request_asgi(
            self.app,
            "GET",
            f"/api/v1/runs/{run_id}",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["run"]["id"], run_id)

    def test_missing_run_returns_404(self) -> None:
        response = request_asgi(
            self.app,
            "GET",
            "/api/v1/runs/999",
        )

        self.assertEqual(response.status_code, 404)

    def test_invalid_duration_is_rejected(self) -> None:
        payload = {
            **self.payload,
            "duration_ms": -10,
        }

        response = request_asgi(
            self.app,
            "POST",
            "/api/v1/runs",
            json_body=payload,
        )

        self.assertEqual(response.status_code, 400)

    def test_create_run_rejects_invalid_utf8_with_400(self) -> None:
        response = request_asgi(
            self.app, "POST", "/api/v1/runs", raw_body=b"\xff\xfe"
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "INVALID_SIMULATION_RUN")

    def test_oversized_duration_is_rejected_without_server_error(self) -> None:
        response = request_asgi(
            self.app,
            "POST",
            "/api/v1/runs",
            raw_body=(
                b'{"status":"completed","coordinates":[{}],"predictions":[{}],'
                b'"model":{},"duration_ms":' + b"9" * 500 + b"}"
            ),
        )
        self.assertEqual(response.status_code, 400)

    def test_non_finite_nested_run_data_is_rejected(self) -> None:
        payload = {
            **self.payload,
            "predictions": [{"temperature_k": float("nan")}],
        }
        response = request_asgi(
            self.app, "POST", "/api/v1/runs", json_body=payload
        )
        self.assertEqual(response.status_code, 400)

    def test_mismatched_prediction_count_is_rejected(self) -> None:
        payload = {
            **self.payload,
            "predictions": [],
        }

        response = request_asgi(
            self.app,
            "POST",
            "/api/v1/runs",
            json_body=payload,
        )

        self.assertEqual(response.status_code, 400)

    def test_invalid_list_limit_is_rejected(self) -> None:
        response = request_asgi(
            self.app,
            "GET",
            "/api/v1/runs?limit=500",
        )

        self.assertEqual(response.status_code, 400)

    def test_data_persists_between_repository_instances(self) -> None:
        self.repository.create_run(
            label="Persistence test",
            status="completed",
            coordinates=self.payload["coordinates"],
            predictions=self.payload["predictions"],
            model=self.payload["model"],
            duration_ms=100,
        )

        second_repository = RunRepository(
            Database(self.repository.database.db_path)
        )

        runs = second_repository.list_runs()

        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["label"], "Persistence test")


if __name__ == "__main__":
    unittest.main()