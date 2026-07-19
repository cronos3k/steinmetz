"""Provider boundary. Adapters may be in-process, isolated workers, or approved HTTP services."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Callable
from typing import Any

from ..artifacts import ArtifactStore
from ..contracts import ProviderInvocation, ProviderManifest
from ..resources import DeviceInfo


@dataclass(frozen=True, slots=True)
class GeneratedMesh:
    glb: bytes
    adherence_mode: str
    model_version: str
    timings_ms: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ProviderRunContext:
    artifacts: ArtifactStore
    work_dir: Path
    device: DeviceInfo
    # The core owns durable job state. Providers can cooperatively observe a cancellation
    # request without knowing about SQLite, FastAPI, or an editor-specific API.
    cancellation_requested: Callable[[], bool] | None = field(
        default=None, repr=False, compare=False
    )
    # Providers may expose coarse, model-neutral lifecycle progress (for example a
    # remote gateway queue state). The core persists it as job events.
    progress_reporter: Callable[[str, str, dict[str, Any]], None] | None = field(
        default=None, repr=False, compare=False
    )

    def is_cancellation_requested(self) -> bool:
        return bool(self.cancellation_requested and self.cancellation_requested())

    def report_progress(self, kind: str, message: str, details: dict[str, Any]) -> None:
        if self.progress_reporter:
            self.progress_reporter(kind, message, details)


class DetailProvider(ABC):
    def __init__(self, manifest: ProviderManifest) -> None:
        self.manifest = manifest

    @abstractmethod
    async def generate(
        self, invocation: ProviderInvocation, context: ProviderRunContext
    ) -> GeneratedMesh:
        """Generate a canonical GLB using only versioned invocation artifacts."""
