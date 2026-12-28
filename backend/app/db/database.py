"""SQLite database initialization and connection management."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class Database:
    """Manage the AeroTwin SQLite database."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        configured_path = db_path or os.getenv(
            "AEROTWIN_DB_PATH",
            "backend/data/aerotwin.db",
        )
        self.db_path = Path(configured_path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection and always close it after use."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")

        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create all backend persistence tables and indexes."""
        with self.connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS simulation_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL DEFAULT 'local',
                    label TEXT,
                    status TEXT NOT NULL,
                    coordinates_json TEXT NOT NULL,
                    predictions_json TEXT NOT NULL,
                    model_json TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._ensure_column(connection, "simulation_runs", "tenant_id", "TEXT NOT NULL DEFAULT 'local'")
            self._ensure_column(connection, "inverse_jobs", "tenant_id", "TEXT NOT NULL DEFAULT 'local'")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_simulation_runs_tenant_created_at ON simulation_runs(tenant_id, created_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_inverse_jobs_tenant_created_at ON inverse_jobs(tenant_id, created_at DESC)"
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_simulation_runs_created_at
                ON simulation_runs(created_at DESC)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS inverse_jobs (
                    job_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL DEFAULT 'local',
                    status TEXT NOT NULL
                        CHECK (status IN ('queued', 'running', 'completed', 'failed')),
                    request_json TEXT NOT NULL,
                    result_json TEXT,
                    error_json TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    CHECK (
                        (status = 'completed' AND result_json IS NOT NULL
                            AND error_json IS NULL)
                        OR (status = 'failed' AND error_json IS NOT NULL
                            AND result_json IS NULL)
                        OR (status IN ('queued', 'running')
                            AND result_json IS NULL AND error_json IS NULL)
                    )
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_inverse_jobs_created_at
                ON inverse_jobs(created_at DESC)
                """
            )

    @staticmethod
    def _ensure_column(connection: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        """Apply a backwards-compatible additive SQLite schema migration."""
        columns = {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}
        if column not in columns:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
