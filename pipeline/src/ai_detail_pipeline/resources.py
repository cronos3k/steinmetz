"""Device inventory and exclusive-resource leases.

Only CUDA and CPU are guaranteed in the core process. AMD iGPU/NPU execution belongs
to a provider that explicitly supplies a compatible runtime (for example ONNX).
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import platform
import subprocess
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator
from urllib.parse import urlparse

import httpx

from .contracts import ProviderManifest
from .errors import ResourceUnavailable


_LOGGER = logging.getLogger(__name__)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

ProgressReporter = Callable[[str, str, dict[str, Any]], None]


def validate_gpu_reclaim_url(url: str) -> str:
    """Accept only an absolute loopback HTTP(S) URL for the GPU reclaim call.

    The reclaim endpoint asks a co-located gateway to unload warm models; it is
    a machine-local maintenance action and must never target a network host.
    """

    parsed = urlparse(url)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname is None
        or parsed.hostname.casefold() not in _LOOPBACK_HOSTS
    ):
        raise ValueError("GPU reclaim URL must be an absolute loopback HTTP(S) URL.")
    if parsed.params or parsed.query or parsed.fragment:
        raise ValueError("GPU reclaim URL must not contain params, a query, or a fragment.")
    return url


@dataclass(frozen=True, slots=True)
class DeviceInfo:
    id: str
    kind: str
    name: str
    total_vram_mb: int | None = None
    free_vram_mb: int | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "total_vram_mb": self.total_vram_mb,
            "free_vram_mb": self.free_vram_mb,
        }


class DeviceProbe:
    @staticmethod
    def inventory() -> list[DeviceInfo]:
        devices: list[DeviceInfo] = []
        try:
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if completed.returncode == 0:
                for row in csv.reader(io.StringIO(completed.stdout)):
                    if len(row) != 4:
                        continue
                    try:
                        index = int(row[0].strip())
                        total = int(row[2].strip())
                        free = int(row[3].strip())
                    except ValueError:
                        continue
                    devices.append(
                        DeviceInfo(
                            id=f"cuda:{index}",
                            kind="cuda",
                            name=row[1].strip(),
                            total_vram_mb=total,
                            free_vram_mb=free,
                        )
                    )
        except (FileNotFoundError, OSError, subprocess.SubprocessError):
            pass
        devices.append(DeviceInfo(id="cpu", kind="cpu", name=platform.processor() or "CPU"))
        return devices


class ResourceManager:
    """Centralizes the one-heavyweight-model-at-a-time invariant for the 3090."""

    def __init__(
        self,
        device_preference: tuple[str, ...],
        vram_reserve_mb: int,
        *,
        gpu_reclaim_url: str | None = None,
        reclaim_transport: httpx.AsyncBaseTransport | None = None,
        reclaim_timeout_seconds: float = 5.0,
        reclaim_probe_attempts: int = 3,
        reclaim_probe_interval_seconds: float = 2.0,
    ) -> None:
        self._device_preference = device_preference
        self._vram_reserve_mb = vram_reserve_mb
        self._gpu_reclaim_url = (
            validate_gpu_reclaim_url(gpu_reclaim_url) if gpu_reclaim_url else None
        )
        self._reclaim_transport = reclaim_transport
        self._reclaim_timeout_seconds = reclaim_timeout_seconds
        self._reclaim_probe_attempts = reclaim_probe_attempts
        self._reclaim_probe_interval_seconds = reclaim_probe_interval_seconds
        self._gpu_lock = asyncio.Lock()
        self._active: dict[str, object] | None = None

    def inventory(self) -> list[DeviceInfo]:
        return DeviceProbe.inventory()

    def active(self) -> dict[str, object] | None:
        return self._active.copy() if self._active else None

    def select(self, manifest: ProviderManifest) -> DeviceInfo:
        # Generic HTTP providers are remote by contract. The opt-in ComfyUI gateway
        # may also be a loopback worker, in which case its declared local CUDA device
        # must participate in the same exclusive 3090 scheduler as subprocess models.
        if manifest.execution.kind == "http" and manifest.execution.egress:
            return DeviceInfo(id="remote", kind="remote", name="External provider")

        devices = {device.id: device for device in self.inventory()}
        candidates = [
            device_id
            for device_id in self._device_preference
            if device_id in manifest.execution.devices
        ]
        candidates.extend(
            device_id
            for device_id in manifest.execution.devices
            if device_id not in candidates and device_id != "remote"
        )
        insufficient_vram_devices: list[str] = []
        for candidate in candidates:
            device = devices.get(candidate)
            if device is None:
                continue
            if device.kind == "cuda":
                free = device.free_vram_mb or 0
                if free - self._vram_reserve_mb < manifest.execution.min_vram_mb:
                    insufficient_vram_devices.append(device.id)
                    continue
            return device
        raise ResourceUnavailable(
            f"No eligible device is available for provider '{manifest.id}'.",
            {
                "provider_id": manifest.id,
                "allowed_devices": manifest.execution.devices,
                "inventory": [device.as_dict() for device in devices.values()],
                "min_vram_mb": manifest.execution.min_vram_mb,
                "vram_reserve_mb": self._vram_reserve_mb,
                "insufficient_vram_devices": insufficient_vram_devices,
            },
        )

    @staticmethod
    def _cuda_free_mb(details: dict[str, Any]) -> int | None:
        """Best-effort largest free-VRAM reading from an admission error's inventory."""

        readings = [
            entry.get("free_vram_mb")
            for entry in details.get("inventory", [])
            if isinstance(entry, dict) and entry.get("kind") == "cuda"
        ]
        readings = [value for value in readings if isinstance(value, int)]
        return max(readings) if readings else None

    async def _request_gpu_release(self) -> str:
        """POST the loopback reclaim URL; classify the result, never raise."""

        assert self._gpu_reclaim_url is not None
        try:
            async with httpx.AsyncClient(
                timeout=self._reclaim_timeout_seconds,
                follow_redirects=False,
                trust_env=False,
                transport=self._reclaim_transport,
            ) as client:
                response = await client.post(self._gpu_reclaim_url)
        except httpx.HTTPError:
            return "gateway_unreachable"
        if response.status_code == 409:
            # The gateway refuses to unload under an active workflow.
            return "gpu_busy"
        if 200 <= response.status_code < 300:
            return "released"
        return "gateway_error"

    def _record_reclaim(
        self,
        manifest: ProviderManifest,
        progress_reporter: ProgressReporter | None,
        outcome: str,
        before_free_mb: int | None,
        after_free_mb: int | None,
    ) -> dict[str, Any]:
        details = {
            "provider_id": manifest.id,
            "outcome": outcome,
            "free_vram_mb_before": before_free_mb,
            "free_vram_mb_after": after_free_mb,
        }
        _LOGGER.info(
            "gpu_reclaim_attempted provider=%s outcome=%s free_vram_mb_before=%s free_vram_mb_after=%s",
            manifest.id,
            outcome,
            before_free_mb,
            after_free_mb,
        )
        if progress_reporter is not None:
            progress_reporter(
                "gpu_reclaim_attempted",
                "Requested GPU memory reclamation from the local gateway before admission.",
                details,
            )
        return details

    async def _reclaim_and_reselect(
        self,
        manifest: ProviderManifest,
        error: ResourceUnavailable,
        progress_reporter: ProgressReporter | None,
    ) -> DeviceInfo:
        """Ask the co-located gateway to free warm models, then re-probe admission.

        Only an insufficient-free-VRAM failure on a real CUDA candidate is
        reclaimable; every other admission failure is re-raised untouched, as is
        the whole path when no reclaim URL is configured.
        """

        if self._gpu_reclaim_url is None or not error.details.get("insufficient_vram_devices"):
            raise error
        before_free_mb = self._cuda_free_mb(error.details)
        outcome = await self._request_gpu_release()
        if outcome == "released":
            last_error = error
            for _ in range(self._reclaim_probe_attempts):
                await asyncio.sleep(self._reclaim_probe_interval_seconds)
                try:
                    device = self.select(manifest)
                except ResourceUnavailable as retry_error:
                    last_error = retry_error
                    continue
                self._record_reclaim(
                    manifest, progress_reporter, outcome, before_free_mb, device.free_vram_mb
                )
                return device
            outcome = "released_still_insufficient"
            error = last_error
            after_free_mb = self._cuda_free_mb(last_error.details)
        else:
            # gpu_busy means the card is legitimately owned by an active gateway
            # workflow; unreachable/error means nothing was freed. Re-probing
            # would only delay the caller's failure.
            after_free_mb = None
        reclaim_details = self._record_reclaim(
            manifest, progress_reporter, outcome, before_free_mb, after_free_mb
        )
        raise ResourceUnavailable(
            str(error),
            {
                **error.details,
                "reclaim_attempted": True,
                "reclaim_outcome": outcome,
                "reclaim_free_vram_mb_before": reclaim_details["free_vram_mb_before"],
                "reclaim_free_vram_mb_after": reclaim_details["free_vram_mb_after"],
            },
        ) from error

    @asynccontextmanager
    async def lease(
        self,
        manifest: ProviderManifest,
        *,
        progress_reporter: ProgressReporter | None = None,
    ) -> AsyncIterator[DeviceInfo]:
        # Take the GPU gate before probing free VRAM. Otherwise two future queue
        # workers could both observe a temporarily free card, then start with stale
        # admission data. A CUDA-capable fallback is conservatively serialized too.
        needs_gpu_gate = manifest.execution.exclusive_gpu or any(
            device_id.startswith("cuda:") for device_id in manifest.execution.devices
        )
        if needs_gpu_gate:
            await self._gpu_lock.acquire()
        try:
            try:
                device = self.select(manifest)
            except ResourceUnavailable as error:
                device = await self._reclaim_and_reselect(manifest, error, progress_reporter)
            self._active = {"provider_id": manifest.id, "device": device.as_dict()}
            yield device
        finally:
            self._active = None
            if needs_gpu_gate:
                self._gpu_lock.release()
