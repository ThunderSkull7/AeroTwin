"""Tenant isolation tests for run and inverse-job persistence."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.app.db.database import Database
from backend.app.db.inverse_repository import InverseJobRepository
from backend.app.db.repository import RunRepository


class TenantIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        database = Database(Path(self.temp_dir.name) / "tenant-isolation.db")
        self.runs = RunRepository(database)
        self.inverse = InverseJobRepository(database)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_simulation_runs_are_isolated_by_tenant(self) -> None:
        run_a = self.runs.create_run(
            label="tenant-a",
            status="completed",
            coordinates=[{"x": 0.0, "y": 0.0, "z": 0.0, "t": 0.0}],
            predictions=[{"temperature": 800.0}],
            model={},
            duration_ms=1.0,
            tenant_id="tenant-a",
        )
        self.runs.create_run(
            label="tenant-b",
            status="completed",
            coordinates=[{"x": 0.0, "y": 0.0, "z": 0.0, "t": 0.0}],
            predictions=[{"temperature": 900.0}],
            model={},
            duration_ms=1.0,
            tenant_id="tenant-b",
        )

        self.assertEqual([item["label"] for item in self.runs.list_runs(tenant_id="tenant-a")], ["tenant-a"])
        self.assertEqual([item["label"] for item in self.runs.list_runs(tenant_id="tenant-b")], ["tenant-b"])
        self.assertIsNone(self.runs.get_run(run_a["id"], tenant_id="tenant-b"))

    def test_inverse_jobs_are_isolated_by_tenant(self) -> None:
        job_a = self.inverse.create_job({"request": "a"}, tenant_id="tenant-a")
        job_b = self.inverse.create_job({"request": "b"}, tenant_id="tenant-b")

        self.assertIsNotNone(self.inverse.get_job(job_a["job_id"], tenant_id="tenant-a"))
        self.assertIsNone(self.inverse.get_job(job_a["job_id"], tenant_id="tenant-b"))
        self.assertEqual([j["job_id"] for j in self.inverse.list_jobs(tenant_id="tenant-a")], [job_a["job_id"]])
        self.assertEqual([j["job_id"] for j in self.inverse.list_jobs(tenant_id="tenant-b")], [job_b["job_id"]])

        self.inverse.update_job(job_a["job_id"], status="running", tenant_id="tenant-a")
        self.assertIsNone(
            self.inverse.update_job(
                job_a["job_id"],
                status="failed",
                error={"code": "TEST"},
                tenant_id="tenant-b",
            )
        )
        self.assertEqual(self.inverse.get_job(job_a["job_id"], tenant_id="tenant-a")["status"], "running")


if __name__ == "__main__":
    unittest.main()
