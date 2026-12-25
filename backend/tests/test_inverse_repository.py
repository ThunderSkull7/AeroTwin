"""Tests for inverse-problem job persistence and lifecycle rules."""

from __future__ import annotations

import math
import tempfile
import threading
import unittest
from pathlib import Path

from backend.app.db.database import Database
from backend.app.db.inverse_repository import InverseJobRepository


class InverseJobRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "inverse_jobs.db"
        self.repository = InverseJobRepository(Database(self.database_path))
        self.request = {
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

    def test_create_job_starts_queued_and_preserves_request(self) -> None:
        job = self.repository.create_job(self.request)

        self.assertTrue(job["job_id"].startswith("inverse_"))
        self.assertEqual(job["status"], "queued")
        self.assertEqual(job["request"], self.request)
        self.assertIsNone(job["result"])
        self.assertIsNone(job["error"])
        self.assertIsNotNone(job["created_at"])
        self.assertIsNotNone(job["updated_at"])

    def test_create_job_rejects_non_dictionary_request(self) -> None:
        with self.assertRaises(ValueError):
            self.repository.create_job(["not", "an", "object"])  # type: ignore[arg-type]

    def test_create_job_rejects_non_finite_json_values(self) -> None:
        with self.assertRaises(ValueError):
            self.repository.create_job({"temperature": math.nan})

        with self.assertRaises(ValueError):
            self.repository.create_job({"temperature": math.inf})

    def test_get_missing_job_returns_none(self) -> None:
        self.assertIsNone(self.repository.get_job("inverse_missing"))

    def test_queued_job_can_move_to_running(self) -> None:
        job = self.repository.create_job(self.request)

        updated = self.repository.update_job(job["job_id"], status="running")

        self.assertEqual(updated["status"], "running")
        self.assertIsNone(updated["result"])
        self.assertIsNone(updated["error"])

    def test_running_job_can_complete_with_result(self) -> None:
        job = self.repository.create_job(self.request)
        self.repository.update_job(job["job_id"], status="running")

        result = {
            "estimated_k": 11.4,
            "estimated_alpha": 3.199865268830786e-6,
            "metrics": {"sensor_mse": 0.25},
        }
        updated = self.repository.update_job(
            job["job_id"],
            status="completed",
            result=result,
        )

        self.assertEqual(updated["status"], "completed")
        self.assertEqual(updated["result"], result)
        self.assertIsNone(updated["error"])

    def test_job_can_fail_with_error(self) -> None:
        job = self.repository.create_job(self.request)

        updated = self.repository.update_job(
            job["job_id"],
            status="failed",
            error={"code": "INFERENCE_FAILED", "message": "Training failed."},
        )

        self.assertEqual(updated["status"], "failed")
        self.assertIsNone(updated["result"])
        self.assertEqual(updated["error"]["code"], "INFERENCE_FAILED")

    def test_unknown_job_update_returns_none(self) -> None:
        self.assertIsNone(
            self.repository.update_job("inverse_missing", status="running")
        )

    def test_invalid_status_is_rejected(self) -> None:
        job = self.repository.create_job(self.request)

        with self.assertRaises(ValueError):
            self.repository.update_job(job["job_id"], status="unknown")

    def test_terminal_payload_combinations_are_validated(self) -> None:
        job = self.repository.create_job(self.request)

        with self.assertRaises(ValueError):
            self.repository.update_job(job["job_id"], status="completed")

        with self.assertRaises(ValueError):
            self.repository.update_job(
                job["job_id"], status="failed", result={"reason": "wrong field"}
            )

        with self.assertRaises(ValueError):
            self.repository.update_job(
                job["job_id"], status="running", error={"reason": "premature"}
            )

    def test_result_and_error_must_be_dictionaries(self) -> None:
        job = self.repository.create_job(self.request)
        self.repository.update_job(job["job_id"], status="running")

        with self.assertRaises(ValueError):
            self.repository.update_job(
                job["job_id"], status="completed", result=["not", "an", "object"]
            )

    def test_lifecycle_rejects_skipped_and_terminal_transitions(self) -> None:
        job = self.repository.create_job(self.request)

        with self.assertRaises(ValueError):
            self.repository.update_job(
                job["job_id"], status="completed", result={"estimated_k": 11.4}
            )

        self.repository.update_job(job["job_id"], status="running")
        self.repository.update_job(
            job["job_id"], status="completed", result={"estimated_k": 11.4}
        )

        with self.assertRaises(ValueError):
            self.repository.update_job(job["job_id"], status="running")

        with self.assertRaises(ValueError):
            self.repository.update_job(
                job["job_id"], status="failed", error={"code": "LATE_FAILURE"}
            )

    def test_list_jobs_and_limit_validation(self) -> None:
        first = self.repository.create_job(self.request)
        second = self.repository.create_job({**self.request, "tag": "second"})

        jobs = self.repository.list_jobs(limit=1)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["job_id"], second["job_id"])
        self.assertEqual(len(self.repository.list_jobs()), 2)
        self.assertNotEqual(first["job_id"], second["job_id"])

        for invalid_limit in (0, 101, True, 1.5, "10"):
            with self.subTest(limit=invalid_limit):
                with self.assertRaises(ValueError):
                    self.repository.list_jobs(limit=invalid_limit)  # type: ignore[arg-type]

    def test_concurrent_transitions_allow_only_one_winner(self) -> None:
        job = self.repository.create_job(self.request)
        barrier = threading.Barrier(2)
        outcomes: list[str] = []
        errors: list[Exception] = []

        def transition(target: str) -> None:
            try:
                barrier.wait(timeout=2)
                self.repository.update_job(job["job_id"], status=target)
                outcomes.append(target)
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=transition, args=("running",)),
            threading.Thread(target=transition, args=("failed",)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)

        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], ValueError)
        self.assertEqual(self.repository.get_job(job["job_id"])["status"], outcomes[0])

    def test_terminal_payloads_reject_non_finite_values(self) -> None:
        job = self.repository.create_job(self.request)
        self.repository.update_job(job["job_id"], status="running")

        with self.assertRaises(ValueError):
            self.repository.update_job(
                job["job_id"], status="completed", result={"estimated_k": math.nan}
            )
        with self.assertRaises(ValueError):
            self.repository.update_job(
                job["job_id"], status="failed", error={"code": math.inf}
            )

        self.assertEqual(self.repository.get_job(job["job_id"])["status"], "running")

    def test_job_persists_between_repository_instances(self) -> None:
        created = self.repository.create_job(self.request)
        second_repository = InverseJobRepository(Database(self.database_path))

        loaded = second_repository.get_job(created["job_id"])

        self.assertEqual(loaded, created)


if __name__ == "__main__":
    unittest.main()
