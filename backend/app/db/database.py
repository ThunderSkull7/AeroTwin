
"""SQLite database initialization and connection management."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator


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
        """Create database tables if they do not already exist."""
        with self.connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS simulation_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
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

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_simulation_runs_created_at
                ON simulation_runs(created_at DESC)
                """
            )
