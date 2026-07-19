"""FastAPI surface intentionally independent of any particular model or editor."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse

from .artifacts import ArtifactNotFoundError
from .config import AppConfig, load_config
from .contracts import (
    ConditionImageUpload,
    DetailJob,
    DetailJobCreate,
    JobEvent,
    MeshAssetUpload,
    ProviderManifest,
)
from .errors import PipelineError
from .jobs import JobNotFoundError
from .service import DetailService


# Condition views are small editor renders; a fixed cap keeps them from
# competing with the configurable mesh upload budget.
CONDITION_IMAGE_MAX_MB = 16


def _service(request: Request) -> DetailService:
    return request.app.state.detail_service


def _http_error(error: PipelineError) -> HTTPException:
    code = status.HTTP_400_BAD_REQUEST
    if error.code in {"unknown_asset", "unknown_pipeline"}:
        code = status.HTTP_404_NOT_FOUND
    elif error.code in {"remote_egress_not_allowed"}:
        code = status.HTTP_403_FORBIDDEN
    elif error.code in {"resource_unavailable"}:
        code = status.HTTP_409_CONFLICT
    elif error.code in {"unknown_condition_image", "provider_capability_mismatch"}:
        code = status.HTTP_422_UNPROCESSABLE_CONTENT
    return HTTPException(status_code=code, detail=error.as_dict())


def create_app(config: AppConfig | None = None) -> FastAPI:
    service = DetailService(config or load_config())

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await service.start()
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(
        title="AI Detail Pipeline",
        version="0.1.0",
        description=(
            "Local-first, provider-neutral orchestration for selected-mesh plus prompt detail jobs. "
            "Model-specific APIs stay behind registered adapters."
        ),
        lifespan=lifespan,
    )
    app.state.detail_service = service

    @app.get("/v1/health")
    async def health(request: Request) -> dict[str, Any]:
        return _service(request).health()

    @app.get("/v1/providers", response_model=list[ProviderManifest])
    async def providers(request: Request) -> list[ProviderManifest]:
        return _service(request).registry.manifests()

    @app.post(
        "/v1/assets/mesh",
        response_model=MeshAssetUpload,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_mesh(
        request: Request,
        glb: UploadFile = File(..., description="Normalized source selection as a GLB 2.0 file."),
    ) -> MeshAssetUpload:
        service = _service(request)
        maximum = service.config.service.max_upload_mb * 1024 * 1024
        content = await glb.read(maximum + 1)
        if len(content) > maximum:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={"code": "upload_too_large", "max_upload_mb": service.config.service.max_upload_mb},
            )
        try:
            return service.upload_mesh(content, glb.filename)
        except PipelineError as exc:
            raise _http_error(exc) from exc
        finally:
            await glb.close()

    @app.post(
        "/v1/assets/condition-image",
        response_model=ConditionImageUpload,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_condition_image(
        request: Request,
        png: UploadFile = File(..., description="Client-rendered canonical condition view as a PNG image."),
    ) -> ConditionImageUpload:
        service = _service(request)
        maximum = CONDITION_IMAGE_MAX_MB * 1024 * 1024
        content = await png.read(maximum + 1)
        if len(content) > maximum:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail={"code": "upload_too_large", "max_upload_mb": CONDITION_IMAGE_MAX_MB},
            )
        try:
            return service.upload_condition_image(content, png.filename)
        except PipelineError as exc:
            raise _http_error(exc) from exc
        finally:
            await png.close()

    @app.post(
        "/v1/detail-jobs",
        response_model=DetailJob,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def create_detail_job(request: Request, body: DetailJobCreate) -> DetailJob:
        try:
            return await _service(request).create_job(body)
        except PipelineError as exc:
            raise _http_error(exc) from exc

    @app.get("/v1/detail-jobs/{job_id}", response_model=DetailJob)
    async def get_detail_job(request: Request, job_id: str) -> DetailJob:
        try:
            return _service(request).get_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.") from exc

    @app.post("/v1/detail-jobs/{job_id}/cancel", response_model=DetailJob)
    async def cancel_detail_job(request: Request, job_id: str) -> DetailJob:
        try:
            return _service(request).cancel_job(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.") from exc

    @app.get("/v1/detail-jobs/{job_id}/events", response_model=list[JobEvent])
    async def job_events(request: Request, job_id: str) -> list[JobEvent]:
        try:
            return _service(request).jobs.events(job_id)
        except JobNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.") from exc

    @app.get("/v1/artifacts/{artifact_id}")
    async def download_artifact(request: Request, artifact_id: str) -> FileResponse:
        try:
            artifacts = _service(request).artifacts
            artifact = artifacts.get_ref(artifact_id)
            return FileResponse(
                artifacts.path_for(artifact_id),
                media_type=artifact.media_type,
                filename=artifact.filename or artifact_id,
            )
        except ArtifactNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found.") from exc

    return app

