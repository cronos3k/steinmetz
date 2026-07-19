"""SQLite-backed durable job records and event history."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .contracts import DetailBundle, DetailJob, DetailJobCreate, JobEvent, JobStatus


def _utcnow() -> datetime:
    return datetime.now(UTC)


class JobNotFoundError(KeyError):
    pass


class JobRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    provider_id TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    cached_from TEXT,
                    cancellation_requested INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT,
                    error_json TEXT
                );
                CREATE INDEX IF NOT EXISTS jobs_cache_key_idx ON jobs(cache_key, status);
                CREATE TABLE IF NOT EXISTS job_events (
                    job_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    message TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    PRIMARY KEY (job_id, sequence),
                    FOREIGN KEY (job_id) REFERENCES jobs(id)
                );
                """
            )

    @staticmethod
    def _encode(model: Any) -> str:
        if hasattr(model, "model_dump"):
            payload = model.model_dump(mode="json")
        else:
            payload = model
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _decode_job(row: sqlite3.Row) -> DetailJob:
        return DetailJob(
            id=row["id"],
            status=JobStatus(row["status"]),
            request=DetailJobCreate.model_validate(json.loads(row["request_json"])),
            provider_id=row["provider_id"],
            cache_key=row["cache_key"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            cached_from=row["cached_from"],
            cancellation_requested=bool(row["cancellation_requested"]),
            result=(
                DetailBundle.model_validate(json.loads(row["result_json"]))
                if row["result_json"]
                else None
            ),
            error=json.loads(row["error_json"]) if row["error_json"] else None,
        )

    def _append_event(
        self,
        connection: sqlite3.Connection,
        job_id: str,
        kind: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        sequence = connection.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 FROM job_events WHERE job_id = ?", (job_id,)
        ).fetchone()[0]
        connection.execute(
            """
            INSERT INTO job_events (job_id, sequence, timestamp, kind, message, details_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                sequence,
                _utcnow().isoformat(),
                kind,
                message,
                self._encode(details or {}),
            ),
        )

    def create(
        self,
        request: DetailJobCreate,
        provider_id: str,
        cache_key: str,
        *,
        status: JobStatus = JobStatus.QUEUED,
        cached_from: str | None = None,
        result: DetailBundle | None = None,
    ) -> DetailJob:
        job_id = uuid.uuid4().hex
        now = _utcnow()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO jobs (
                    id, status, request_json, provider_id, cache_key, created_at, updated_at,
                    cached_from, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    status.value,
                    self._encode(request),
                    provider_id,
                    cache_key,
                    now.isoformat(),
                    now.isoformat(),
                    cached_from,
                    self._encode(result) if result else None,
                ),
            )
            self._append_event(
                connection,
                job_id,
                "job_created",
                "Cache hit; result linked to a prior job." if cached_from else "Job accepted.",
                {"provider_id": provider_id, "cached_from": cached_from},
            )
        return self.get(job_id)

    def get(self, job_id: str) -> DetailJob:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobNotFoundError(job_id)
        return self._decode_job(row)

    def find_succeeded_by_cache_key(self, cache_key: str) -> DetailJob | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM jobs
                WHERE cache_key = ? AND status = ? AND result_json IS NOT NULL
                ORDER BY updated_at DESC LIMIT 1
                """,
                (cache_key, JobStatus.SUCCEEDED.value),
            ).fetchone()
        return self._decode_job(row) if row is not None else None

    def set_running(self, job_id: str) -> DetailJob:
        return self._set_state(job_id, JobStatus.RUNNING, "job_started", "Provider work started.")

    def set_succeeded(self, job_id: str, result: DetailBundle) -> DetailJob:
        now = _utcnow()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs SET status = ?, result_json = ?, updated_at = ?
                WHERE id = ? AND status = ?
                """,
                (
                    JobStatus.SUCCEEDED.value,
                    self._encode(result),
                    now.isoformat(),
                    job_id,
                    JobStatus.RUNNING.value,
                ),
            )
            if cursor.rowcount != 1:
                raise JobNotFoundError(job_id)
            self._append_event(connection, job_id, "job_succeeded", "Result validated and registered.")
        return self.get(job_id)

    def set_failed(self, job_id: str, error: dict[str, Any]) -> DetailJob:
        now = _utcnow()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status = ?, error_json = ?, updated_at = ? WHERE id = ?",
                (JobStatus.FAILED.value, self._encode(error), now.isoformat(), job_id),
            )
            if cursor.rowcount != 1:
                raise JobNotFoundError(job_id)
            self._append_event(connection, job_id, "job_failed", "Job failed.", error)
        return self.get(job_id)

    def request_cancel(self, job_id: str) -> DetailJob:
        now = _utcnow()
        with self._connect() as connection:
            row = connection.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise JobNotFoundError(job_id)
            status = JobStatus(row["status"])
            if status in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED}:
                return self.get(job_id)
            if status is JobStatus.QUEUED:
                connection.execute(
                    "UPDATE jobs SET status = ?, cancellation_requested = 1, updated_at = ? WHERE id = ?",
                    (JobStatus.CANCELLED.value, now.isoformat(), job_id),
                )
                self._append_event(connection, job_id, "job_cancelled", "Queued job cancelled.")
            else:
                connection.execute(
                    "UPDATE jobs SET cancellation_requested = 1, updated_at = ? WHERE id = ?",
                    (now.isoformat(), job_id),
                )
                self._append_event(
                    connection,
                    job_id,
                    "cancellation_requested",
                    "Cancellation will be observed at the next provider boundary.",
                )
        return self.get(job_id)

    def set_cancelled(self, job_id: str, message: str = "Job cancelled.") -> DetailJob:
        now = _utcnow()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status = ?, updated_at = ? WHERE id = ?",
                (JobStatus.CANCELLED.value, now.isoformat(), job_id),
            )
            if cursor.rowcount != 1:
                raise JobNotFoundError(job_id)
            self._append_event(connection, job_id, "job_cancelled", message)
        return self.get(job_id)

    def queued_ids(self) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id FROM jobs WHERE status = ? ORDER BY created_at ASC", (JobStatus.QUEUED.value,)
            ).fetchall()
        return [str(row["id"]) for row in rows]

    def mark_interrupted_jobs_failed(self) -> int:
        now = _utcnow()
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id FROM jobs WHERE status = ?", (JobStatus.RUNNING.value,)
            ).fetchall()
            for row in rows:
                job_id = str(row["id"])
                error = {"code": "service_restarted", "message": "Service stopped while the job was running."}
                connection.execute(
                    """
                    UPDATE jobs SET status = ?, error_json = ?, updated_at = ? WHERE id = ?
                    """,
                    (JobStatus.FAILED.value, self._encode(error), now.isoformat(), job_id),
                )
                self._append_event(connection, job_id, "job_failed", "Interrupted by service restart.", error)
        return len(rows)

    def events(self, job_id: str) -> list[JobEvent]:
        # Verify the job exists before returning an empty event stream.
        self.get(job_id)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT sequence, timestamp, kind, message, details_json FROM job_events WHERE job_id = ? ORDER BY sequence",
                (job_id,),
            ).fetchall()
        return [
            JobEvent(
                sequence=row["sequence"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
                kind=row["kind"],
                message=row["message"],
                details=json.loads(row["details_json"]),
            )
            for row in rows
        ]

    def append_event(
        self,
        job_id: str,
        kind: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Record provider lifecycle progress without exposing repository internals.

        The method intentionally accepts only the generic event shape so adapters do
        not become coupled to a particular job status or external worker protocol.
        """

        with self._connect() as connection:
            exists = connection.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if exists is None:
                raise JobNotFoundError(job_id)
            self._append_event(connection, job_id, kind, message, details)

    def _set_state(self, job_id: str, state: JobStatus, kind: str, message: str) -> DetailJob:
        now = _utcnow()
        with self._connect() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status = ?, updated_at = ? WHERE id = ? AND status = ?",
                (state.value, now.isoformat(), job_id, JobStatus.QUEUED.value),
            )
            if cursor.rowcount != 1:
                raise JobNotFoundError(job_id)
            self._append_event(connection, job_id, kind, message)
        return self.get(job_id)
