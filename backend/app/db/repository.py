"""Repository for saving and retrieving simulation runs."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from backend.app.db.database import Database


class RunRepository:
    """Database operations for simulation history."""

    def __init__(self, database: Database) -> None:
        self.database = database
        self.database.initialize()

    def create_run(
        self,
        *,
        label: str | None,
        status: str,
        coordinates: list[dict[str, Any]],
        predictions: list[dict[str, Any]],
        model: dict[str, Any],
        duration_ms: float,
    ) -> dict[str, Any]:
        """Save one completed or failed simulation run."""

        with self.database.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO simulation_runs (
                    label,
                    status,
                    coordinates_json,
                    predictions_json,
                    model_json,
                    duration_ms
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    label,
                    status,
                    json.dumps(coordinates, allow_nan=False),
                    json.dumps(predictions, allow_nan=False),
                    json.dumps(model, allow_nan=False),
                    duration_ms,
                ),
            )

            run_id = cursor.lastrowid

        result = self.get_run(int(run_id))

        if result is None:
            raise RuntimeError("Saved simulation run could not be retrieved.")

        return result

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        """Retrieve one simulation run by ID."""

        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM simulation_runs
                WHERE id = ?
                """,
                (run_id,),
            ).fetchone()

        return self._serialize(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent simulation runs."""

        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM simulation_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [self._serialize(row) for row in rows]

    @staticmethod
    def _serialize(row: sqlite3.Row) -> dict[str, Any]:
        """Convert a database row into an API-friendly dictionary."""

        return {
            "id": row["id"],
            "label": row["label"],
            "status": row["status"],
            "coordinates": json.loads(row["coordinates_json"]),
            "predictions": json.loads(row["predictions_json"]),
            "model": json.loads(row["model_json"]),
            "duration_ms": row["duration_ms"],
            "created_at": row["created_at"],
        }