"""Content-addressed artifact storage, local by default."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .contracts import ArtifactRef


class ArtifactNotFoundError(KeyError):
    pass


def _utcnow() -> datetime:
    return datetime.now(UTC)


class ArtifactStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.objects_dir = data_dir / "objects"
        self.jobs_dir = data_dir / "jobs"
        self.database_path = data_dir / "metadata.sqlite3"
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._initialize_database()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize_database(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY,
                    media_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    filename TEXT,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )

    def _path_for_id(self, artifact_id: str) -> Path:
        return self.objects_dir / artifact_id[:2] / artifact_id[2:]

    def put_bytes(
        self,
        content: bytes,
        media_type: str,
        *,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRef:
        digest = hashlib.sha256(content).hexdigest()
        object_path = self._path_for_id(digest)
        object_path.parent.mkdir(parents=True, exist_ok=True)
        if not object_path.exists():
            descriptor, temporary_name = tempfile.mkstemp(prefix=".upload-", dir=object_path.parent)
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(content)
                    handle.flush()
                    os.fsync(handle.fileno())
                try:
                    os.replace(temporary_name, object_path)
                except FileExistsError:
                    # Another request stored the same digest while this one was writing.
                    os.unlink(temporary_name)
            finally:
                if os.path.exists(temporary_name):
                    os.unlink(temporary_name)

        created_at = _utcnow()
        stored_metadata = metadata or {}
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO artifacts
                    (id, media_type, size_bytes, filename, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    digest,
                    media_type,
                    len(content),
                    filename,
                    created_at.isoformat(),
                    json.dumps(stored_metadata, sort_keys=True, separators=(",", ":")),
                ),
            )
        return self.get_ref(digest)

    def put_json(
        self,
        payload: dict[str, Any],
        *,
        filename: str = "manifest.json",
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactRef:
        content = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return self.put_bytes(
            content,
            "application/json",
            filename=filename,
            metadata=metadata,
        )

    def get_ref(self, artifact_id: str) -> ArtifactRef:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id, media_type, size_bytes, filename, created_at, metadata_json FROM artifacts WHERE id = ?",
                (artifact_id,),
            ).fetchone()
        if row is None:
            raise ArtifactNotFoundError(artifact_id)
        return ArtifactRef(
            id=row["id"],
            sha256=row["id"],
            media_type=row["media_type"],
            size_bytes=row["size_bytes"],
            filename=row["filename"],
            created_at=datetime.fromisoformat(row["created_at"]),
            metadata=json.loads(row["metadata_json"]),
        )

    def read_bytes(self, artifact_id: str) -> bytes:
        # Confirm it is a registered artifact rather than exposing a constructed path.
        self.get_ref(artifact_id)
        path = self._path_for_id(artifact_id)
        if not path.exists():
            raise ArtifactNotFoundError(artifact_id)
        return path.read_bytes()

    def path_for(self, artifact_id: str) -> Path:
        self.get_ref(artifact_id)
        path = self._path_for_id(artifact_id)
        if not path.exists():
            raise ArtifactNotFoundError(artifact_id)
        return path

