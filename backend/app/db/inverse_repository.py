"""Persistence operations for inverse-problem jobs."""

from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any

from backend.app.db.database import Database

INVERSE_JOB_STATUSES = frozenset({"queued", "running", "completed", "failed"})
_ALLOWED_TRANSITIONS = {
    "queued": frozenset({"running", "failed"}),
    "running": frozenset({"completed", "failed"}),
    "completed": frozenset(),
    "failed": frozenset(),
}


class InverseJobRepository:
    """Create, update, and retrieve inverse-estimation jobs."""

    def __init__(self, database: Database) -> None:
        self.database = database
        self.database.initialize()

    def create_job(self, request: dict[str, Any], tenant_id: str = "local") -> dict[str, Any]:
        """Persist a new queued job and return its public representation."""
        if not isinstance(request, dict):
            raise ValueError("request must be a dictionary.")

        job_id = f"inverse_{uuid.uuid4().hex}"
        request_json = json.dumps(request, allow_nan=False)

        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO inverse_jobs (job_id, tenant_id, status, request_json)
                VALUES (?, ?, 'queued', ?)
                """,
                (job_id, tenant_id, request_json),
            )

        job = self.get_job(job_id, tenant_id=tenant_id)
        if job is None:
            raise RuntimeError("Created inverse job could not be retrieved.")
        return job

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        result: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
        tenant_id: str = "local",
    ) -> dict[str, Any] | None:
        """Update a job using the defined one-way lifecycle transitions."""
        if not isinstance(status, str) or status not in INVERSE_JOB_STATUSES:
            raise ValueError(f"Unsupported inverse job status: {status!r}.")

        if result is not None and not isinstance(result, dict):
            raise ValueError("result must be a dictionary.")
        if error is not None and not isinstance(error, dict):
            raise ValueError("error must be a dictionary.")

        if status == "completed":
            if result is None or error is not None:
                raise ValueError("Completed jobs require a result and no error.")
        elif status == "failed":
            if error is None or result is not None:
                raise ValueError("Failed jobs require an error and no result.")
        elif result is not None or error is not None:
            raise ValueError("Non-terminal jobs cannot contain result or error data.")

        result_json = (
            json.dumps(result, allow_nan=False) if result is not None else None
        )
        error_json = (
            json.dumps(error, allow_nan=False) if error is not None else None
        )

        with self.database.connect() as connection:
            # Serialize lifecycle transitions so concurrent workers cannot both
            # observe the same prior state and overwrite one another.
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT status FROM inverse_jobs WHERE job_id = ? AND tenant_id = ?",
                (job_id, tenant_id),
            ).fetchone()
            if row is None:
                return None

            current_status = row["status"]
            if status not in _ALLOWED_TRANSITIONS[current_status]:
                raise ValueError(
                    f"Invalid inverse job transition: "
                    f"{current_status!r} -> {status!r}."
                )

            connection.execute(
                """
                UPDATE inverse_jobs
                SET status = ?, result_json = ?, error_json = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE job_id = ? AND tenant_id = ?
                """,
                (status, result_json, error_json, job_id, tenant_id),
            )

        return self.get_job(job_id, tenant_id=tenant_id)

    def get_job(self, job_id: str, tenant_id: str = "local") -> dict[str, Any] | None:
        """Retrieve one inverse job by its identifier."""
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM inverse_jobs WHERE job_id = ? AND tenant_id = ?",
                (job_id, tenant_id),
            ).fetchone()
        return self._serialize(row) if row else None

    def list_jobs(self, limit: int = 50, tenant_id: str = "local") -> list[dict[str, Any]]:
        """List newest inverse jobs, with a defensive limit check."""
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            raise ValueError("limit must be an integer between 1 and 100.")

        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM inverse_jobs
                WHERE tenant_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (tenant_id, limit),
            ).fetchall()
        return [self._serialize(row) for row in rows]

    @staticmethod
    def _serialize(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "status": row["status"],
            "request": json.loads(row["request_json"]),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "error": json.loads(row["error_json"]) if row["error_json"] else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
