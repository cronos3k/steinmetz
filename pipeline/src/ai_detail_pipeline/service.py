"""Durable async job service around the provider-neutral pipeline engine."""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
from contextlib import suppress
from typing import Any

from .artifacts import ArtifactNotFoundError, ArtifactStore
from .config import AppConfig
from .contracts import (
    ConditionImageUpload,
    DetailBundle,
    DetailJob,
    DetailJobCreate,
    JobStatus,
    MeshAssetUpload,
)
from .errors import PipelineError
from .glb import validate_glb
from .jobs import JobNotFoundError, JobRepository
from .pipeline import CONDITION_COMPILER_VERSION, PipelineEngine
from .providers.registry import ProviderRegistry
from .resources import ResourceManager


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class DetailService:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.artifacts = ArtifactStore(config.service.data_dir)
        self.jobs = JobRepository(self.artifacts.database_path)
        self.registry = ProviderRegistry(config.providers)
        self.resources = ResourceManager(
            config.execution.device_preference,
            config.execution.vram_reserve_mb,
            gpu_reclaim_url=config.execution.gpu_reclaim_url,
        )
        self.engine = PipelineEngine(self.artifacts, self.registry, self.resources)
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._runner_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self._runner_task is not None:
            return
        self.jobs.mark_interrupted_jobs_failed()
        for job_id in self.jobs.queued_ids():
            await self._queue.put(job_id)
        self._runner_task = asyncio.create_task(self._worker_loop(), name="meshdetail-job-runner")

    async def stop(self) -> None:
        if self._runner_task is None:
            return
        self._runner_task.cancel()
        with suppress(asyncio.CancelledError):
            await self._runner_task
        self._runner_task = None

    def upload_mesh(self, content: bytes, filename: str | None = None) -> MeshAssetUpload:
        validation = validate_glb(content)
        if not validation.valid:
            raise PipelineError(
                "invalid_source_glb",
                "Uploaded file is not a valid GLB 2.0 mesh.",
                {"warnings": validation.warnings},
            )
        asset = self.artifacts.put_bytes(
            content,
            "model/gltf-binary",
            filename=filename or "selection.glb",
            metadata={"validation": validation.model_dump(mode="json")},
        )
        return MeshAssetUpload(asset=asset, validation=validation)

    def upload_condition_image(self, content: bytes, filename: str | None = None) -> ConditionImageUpload:
        if not content.startswith(PNG_MAGIC):
            raise PipelineError(
                "invalid_condition_png",
                "Uploaded file is not a PNG image.",
            )
        asset = self.artifacts.put_bytes(
            content,
            "image/png",
            filename=filename or "condition-view.png",
        )
        return ConditionImageUpload(asset=asset)

    def _resolve_provider_id(self, request: DetailJobCreate) -> tuple[str, str]:
        try:
            pipeline = self.config.pipelines[request.pipeline]
        except KeyError as exc:
            raise PipelineError(
                "unknown_pipeline",
                f"Pipeline '{request.pipeline}' is not configured.",
                {"configured": sorted(self.config.pipelines)},
            ) from exc
        provider_id = request.routing.provider_id or pipeline.provider_id
        manifest = self.registry.manifest(provider_id)
        if manifest.execution.egress and request.routing.mode.value != "allow_remote":
            raise PipelineError(
                "remote_egress_not_allowed",
                f"Provider '{provider_id}' is remote and requires routing.mode='allow_remote'.",
                {"provider_id": provider_id},
            )
        return provider_id, pipeline.version

    def _cache_key(
        self,
        request: DetailJobCreate,
        provider_id: str,
        pipeline_version: str,
    ) -> str:
        manifest = self.registry.manifest(provider_id)
        identity = {
            "cache_api": "detail-job-cache/v1",
            "source_mesh_sha256": request.asset_id,
            "prompt": request.prompt,
            "seed": request.seed,
            "quality_profile": request.quality_profile,
            "constraints": request.constraints.model_dump(mode="json"),
            "placement": request.placement.model_dump(mode="json") if request.placement else None,
            "pipeline": {"id": request.pipeline, "version": pipeline_version},
            "provider": manifest.model_dump(mode="json"),
            "provider_options": request.provider_options.get(provider_id, {}),
            "condition_compiler_version": CONDITION_COMPILER_VERSION,
        }
        if request.condition_images:
            # Different client renders must never reuse each other's cached
            # results; the key is only added when views are present so prior
            # image-free cache identities stay valid.
            identity["condition_images"] = {
                view: request.condition_images[view] for view in sorted(request.condition_images)
            }
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    async def create_job(self, request: DetailJobCreate) -> DetailJob:
        # Persist the actual seed before queueing so every non-cached run is reproducible.
        if request.seed is None:
            request = request.model_copy(update={"seed": secrets.randbits(63)})
        try:
            self.artifacts.get_ref(request.asset_id)
        except ArtifactNotFoundError as exc:
            raise PipelineError(
                "unknown_asset",
                f"Mesh asset '{request.asset_id}' does not exist in this local artifact store.",
            ) from exc
        for view, image_id in sorted(request.condition_images.items()):
            try:
                image_ref = self.artifacts.get_ref(image_id)
            except ArtifactNotFoundError as exc:
                raise PipelineError(
                    "unknown_condition_image",
                    f"Condition image '{view}' references artifact '{image_id}' "
                    "which does not exist in this local artifact store.",
                    {"view": view, "artifact_id": image_id},
                ) from exc
            if image_ref.media_type != "image/png":
                raise PipelineError(
                    "unknown_condition_image",
                    f"Condition image '{view}' references artifact '{image_id}' "
                    "which is not a stored image/png artifact.",
                    {"view": view, "artifact_id": image_id, "media_type": image_ref.media_type},
                )
        provider_id, pipeline_version = self._resolve_provider_id(request)
        if request.condition_images:
            manifest = self.registry.manifest(provider_id)
            if "condition_images" not in manifest.capabilities.inputs:
                raise PipelineError(
                    "provider_capability_mismatch",
                    f"Provider '{provider_id}' does not accept client-supplied condition images.",
                    {
                        "required_input": "condition_images",
                        "supported": sorted(manifest.capabilities.inputs),
                    },
                )
        cache_key = self._cache_key(request, provider_id, pipeline_version)
        if self.config.service.cache_enabled:
            cached = self.jobs.find_succeeded_by_cache_key(cache_key)
            if cached and cached.result:
                return self.jobs.create(
                    request,
                    provider_id,
                    cache_key,
                    status=JobStatus.SUCCEEDED,
                    cached_from=cached.id,
                    result=cached.result,
                )
        job = self.jobs.create(request, provider_id, cache_key)
        await self._queue.put(job.id)
        return job

    def get_job(self, job_id: str) -> DetailJob:
        return self.jobs.get(job_id)

    def cancel_job(self, job_id: str) -> DetailJob:
        return self.jobs.request_cancel(job_id)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "data_dir": str(self.config.service.data_dir),
            "queue_depth": self._queue.qsize(),
            "active_lease": self.resources.active(),
            "devices": [device.as_dict() for device in self.resources.inventory()],
            "providers": [manifest.model_dump(mode="json") for manifest in self.registry.manifests()],
        }

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                await self._run_job(job_id)
            finally:
                self._queue.task_done()

    async def _run_job(self, job_id: str) -> None:
        try:
            queued = self.jobs.get(job_id)
        except JobNotFoundError:
            return
        if queued.status is not JobStatus.QUEUED:
            return
        if queued.cancellation_requested:
            self.jobs.set_cancelled(job_id, "Job was cancelled before provider execution.")
            return

        def cancellation_requested() -> bool:
            # The provider never receives repository access. A cheap, durable lookup
            # lets polling adapters observe a cancellation that arrived while they
            # were waiting on an external queue.
            try:
                return self.jobs.get(job_id).cancellation_requested
            except JobNotFoundError:
                return True

        def report_provider_progress(kind: str, message: str, details: dict[str, Any]) -> None:
            try:
                self.jobs.append_event(job_id, kind, message, details)
            except JobNotFoundError:
                # A deleted/unavailable job must not make a provider keep running.
                # The cancellation probe above will stop a cooperative adapter.
                return

        try:
            job = self.jobs.set_running(job_id)
            pipeline_version = self.config.pipelines[job.request.pipeline].version
            bundle = await self.engine.execute(
                job,
                pipeline_version,
                cancellation_requested=cancellation_requested,
                progress_reporter=report_provider_progress,
            )
            current = self.jobs.get(job_id)
            if current.cancellation_requested:
                self.jobs.set_cancelled(job_id, "Job cancelled after the active provider stage.")
            else:
                self.jobs.set_succeeded(job_id, bundle)
        except asyncio.CancelledError:
            raise
        except PipelineError as exc:
            # A cancellation may have raced a provider error; cancellation wins for the user-facing state.
            current = self.jobs.get(job_id)
            if current.cancellation_requested or exc.code == "provider_cancelled":
                self.jobs.set_cancelled(job_id, str(exc))
            else:
                self.jobs.set_failed(job_id, exc.as_dict())
        except Exception as exc:  # pragma: no cover - defensive persistence boundary
            current = self.jobs.get(job_id)
            if current.cancellation_requested:
                self.jobs.set_cancelled(job_id, "Job cancelled during provider execution.")
            else:
                self.jobs.set_failed(
                    job_id,
                    {"code": "internal_error", "message": str(exc), "details": {}},
                )


__all__ = ["DetailService", "ArtifactNotFoundError", "JobNotFoundError"]
