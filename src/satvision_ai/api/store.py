"""Small SQLite repository with one connection per operation."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from satvision_ai.api.security import token_matches


class ResourceNotFound(LookupError):
    """Raised for missing resources and resources without a valid capability."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class JobStore:
    """SQLite persistence for upload metadata and processing jobs."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=15.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    def initialize(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS images (
                    image_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    inspection_json TEXT NOT NULL,
                    token_hash TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    image_id TEXT NOT NULL REFERENCES images(image_id),
                    owner_token_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('queued','processing','completed','failed')),
                    request_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    output_path TEXT,
                    preview_path TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS jobs_owner_created
                    ON jobs(owner_token_hash, created_at DESC);
                CREATE INDEX IF NOT EXISTS jobs_image_created
                    ON jobs(image_id, created_at DESC);
                """
            )

    def recover_unfinished(self) -> int:
        """Mark work lost from the in-memory queue during a prior server run."""
        now = utc_now()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status='failed', error=?, updated_at=? "
                "WHERE status IN ('queued','processing')",
                ("job interrupted by server restart", now),
            )
            return cursor.rowcount

    def unfinished_paths(self) -> list[str]:
        """List output locations for jobs that cannot resume after a process restart."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT output_path,preview_path FROM jobs WHERE status IN ('queued','processing')"
            ).fetchall()
        return [path for row in rows for path in row if path]

    def create_image(
        self,
        image_id: str,
        file_path: Path,
        inspection: dict[str, Any],
        token_hash: str,
        file_size_bytes: int,
    ) -> str:
        uploaded_at = utc_now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO images VALUES (?, ?, ?, ?, ?, ?)",
                (
                    image_id,
                    str(file_path),
                    json.dumps(inspection, separators=(",", ":")),
                    token_hash,
                    file_size_bytes,
                    uploaded_at,
                ),
            )
        return uploaded_at

    def get_image(self, image_id: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM images WHERE image_id=?", (image_id,)).fetchone()
        if row is None:
            raise ResourceNotFound
        return self._image_dict(row)

    def authorized_image(self, image_id: str, token: str) -> dict[str, Any]:
        image = self.get_image(image_id)
        if not token_matches(token, image["token_hash"]):
            raise ResourceNotFound
        return image

    @staticmethod
    def _image_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "image_id": row["image_id"],
            "file_path": row["file_path"],
            "inspection": json.loads(row["inspection_json"]),
            "token_hash": row["token_hash"],
            "file_size_bytes": row["file_size_bytes"],
            "uploaded_at": row["uploaded_at"],
        }

    def create_job(
        self,
        job_id: str,
        image: dict[str, Any],
        request: dict[str, Any],
        output_path: Path,
        preview_path: Path,
    ) -> str:
        now = utc_now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO jobs "
                "(job_id,image_id,owner_token_hash,status,request_json,output_path,preview_path,created_at,updated_at) "
                "VALUES (?,?,?,'queued',?,?,?,?,?)",
                (
                    job_id,
                    image["image_id"],
                    image["token_hash"],
                    json.dumps(request, separators=(",", ":")),
                    str(output_path),
                    str(preview_path),
                    now,
                    now,
                ),
            )
        return now

    def update_job(
        self,
        job_id: str,
        status: str,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        now = utc_now()
        with self._connect() as connection:
            connection.execute(
                "UPDATE jobs SET status=?,result_json=?,error=?,updated_at=? WHERE job_id=?",
                (
                    status,
                    json.dumps(result, separators=(",", ":")) if result is not None else None,
                    error,
                    now,
                    job_id,
                ),
            )

    def get_authorized_job(self, job_id: str, token: str) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None or not token_matches(token, row["owner_token_hash"]):
            raise ResourceNotFound
        return self._job_dict(row)

    def get_job_internal(self, job_id: str) -> dict[str, Any]:
        """Load a job for the trusted in-process worker."""
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise ResourceNotFound
        return self._job_dict(row)

    def history(self, token: str, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
        from satvision_ai.api.security import token_digest

        owner_hash = token_digest(token)
        with self._connect() as connection:
            total = connection.execute(
                "SELECT COUNT(*) FROM jobs WHERE owner_token_hash=?", (owner_hash,)
            ).fetchone()[0]
            rows = connection.execute(
                "SELECT * FROM jobs WHERE owner_token_hash=? "
                "ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (owner_hash, limit, offset),
            ).fetchall()
        return [self._job_dict(row) for row in rows], int(total)

    def delete_authorized_job(self, job_id: str, token: str) -> dict[str, Any]:
        job = self.get_authorized_job(job_id, token)
        with self._connect() as connection:
            connection.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))
        return job

    def mark_queued_interrupted(self) -> int:
        now = utc_now()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status='failed',error=?,updated_at=? WHERE status='queued'",
                ("job not started before server shutdown", now),
            )
            return cursor.rowcount

    @staticmethod
    def _job_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "image_id": row["image_id"],
            "owner_token_hash": row["owner_token_hash"],
            "status": row["status"],
            "request": json.loads(row["request_json"]),
            "result": json.loads(row["result_json"]) if row["result_json"] else None,
            "error": row["error"],
            "output_path": row["output_path"],
            "preview_path": row["preview_path"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
