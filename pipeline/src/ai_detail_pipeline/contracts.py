"""Versioned, model-neutral contracts shared by the API and provider workers."""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


PROVIDER_API_VERSION = "detail-provider/v1"
PROVIDER_RESULT_API_VERSION = "detail-provider-result/v1"
CONDITION_API_VERSION = "mesh-conditions/v1"

# The canonical six-view names shared with the comfy-detail-gateway contract.
CONDITION_VIEW_NAMES = ("front", "rear", "left", "right", "top", "bottom")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArtifactRef(StrictModel):
    """An immutable, content-addressed object held by the local artifact store."""

    id: str = Field(pattern=r"^[a-f0-9]{64}$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    media_type: str
    size_bytes: int = Field(ge=0)
    filename: str | None = None
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class Bounds(StrictModel):
    minimum: tuple[float, float, float]
    maximum: tuple[float, float, float]

    @model_validator(mode="after")
    def validate_order(self) -> "Bounds":
        if any(low > high for low, high in zip(self.minimum, self.maximum, strict=True)):
            raise ValueError("bounds minimum must not exceed maximum")
        return self

    @property
    def extent(self) -> tuple[float, float, float]:
        return tuple(high - low for low, high in zip(self.minimum, self.maximum, strict=True))


class GlbValidation(StrictModel):
    valid: bool
    glb_version: int | None = None
    declared_length: int | None = None
    bounds: Bounds | None = None
    triangle_count: int | None = Field(default=None, ge=0)
    has_node_transforms: bool = False
    warnings: list[str] = Field(default_factory=list)


class DetailConstraints(StrictModel):
    """Provider-independent constraints used for validation and cache identity."""

    coordinate_space: Literal["unit_box", "world"] = "unit_box"
    envelope_padding: float = Field(default=0.05, ge=0.0, le=10.0)
    max_triangles: int = Field(default=500_000, ge=1)
    preserve_proxy_mesh: bool = True


class PlacementManifest(StrictModel):
    """How the unit-box result returns to the editor's world coordinates."""

    coordinate_system: str = Field(default="right_handed_y_up", min_length=1, max_length=128)
    world_from_normalized: tuple[float, ...] = Field(min_length=16, max_length=16)
    source_proxy_asset_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class RoutingMode(StrEnum):
    LOCAL_ONLY = "local_only"
    ALLOW_REMOTE = "allow_remote"


class RoutingPolicy(StrictModel):
    mode: RoutingMode = RoutingMode.LOCAL_ONLY
    provider_id: str | None = Field(default=None, min_length=1, max_length=128)


class DetailJobCreate(StrictModel):
    asset_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    prompt: str = Field(min_length=1, max_length=8_000)
    seed: int | None = None
    quality_profile: str = Field(default="draft", min_length=1, max_length=128)
    pipeline: str = Field(default="default", min_length=1, max_length=128)
    constraints: DetailConstraints = Field(default_factory=DetailConstraints)
    placement: PlacementManifest | None = None
    routing: RoutingPolicy = Field(default_factory=RoutingPolicy)
    # Provider settings remain namespaced and opaque to the public core API.
    provider_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # Optional client-rendered condition views, keyed by canonical view name and
    # referencing previously uploaded image/png artifacts by content address.
    condition_images: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_condition_images(self) -> "DetailJobCreate":
        for view, artifact_id in self.condition_images.items():
            if view not in CONDITION_VIEW_NAMES:
                raise ValueError(
                    f"condition_images view '{view}' is not one of the canonical views: "
                    + ", ".join(CONDITION_VIEW_NAMES)
                )
            if not re.fullmatch(r"[a-f0-9]{64}", artifact_id):
                raise ValueError(
                    f"condition_images['{view}'] must be a 64-character hex artifact id"
                )
        return self


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProviderCapabilities(StrictModel):
    inputs: list[str]
    outputs: list[str]
    adherence_modes: list[str]


class ProviderExecution(StrictModel):
    kind: Literal["in_process", "isolated_subprocess", "http"]
    devices: list[str]
    exclusive_gpu: bool = False
    min_vram_mb: int = Field(default=0, ge=0)
    unload_strategy: Literal["none", "process_exit"] = "none"
    egress: bool = False


class ProviderManifest(StrictModel):
    id: str = Field(min_length=1, max_length=128)
    adapter: Literal["passthrough", "subprocess", "http", "comfyui", "tripo"]
    provider_api: Literal[PROVIDER_API_VERSION] = PROVIDER_API_VERSION
    version: str = Field(min_length=1, max_length=512)
    capabilities: ProviderCapabilities
    execution: ProviderExecution
    settings: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_adapter_execution_boundary(self) -> "ProviderManifest":
        expected_kind = {
            "passthrough": "in_process",
            "subprocess": "isolated_subprocess",
            "http": "http",
            # ComfyUI is reached through a separately versioned gateway HTTP API.
            # It may be a loopback worker or an explicitly approved remote worker.
            "comfyui": "http",
            # Tripo3D is always a remote cloud API; it shares the strict HTTP
            # egress discipline (egress=true, devices=['remote']).
            "tripo": "http",
        }[self.adapter]
        if self.execution.kind != expected_kind:
            raise ValueError(
                f"adapter '{self.adapter}' requires execution.kind='{expected_kind}'"
            )
        if self.adapter in {"http", "tripo"}:
            if not self.execution.egress:
                raise ValueError("HTTP providers must declare egress=true")
            if self.execution.devices != ["remote"]:
                raise ValueError("HTTP providers must declare devices=['remote']")
        elif self.adapter == "comfyui":
            if self.execution.egress and self.execution.devices != ["remote"]:
                raise ValueError("remote ComfyUI providers must declare devices=['remote']")
            if not self.execution.egress and "remote" in self.execution.devices:
                raise ValueError("local ComfyUI providers cannot declare a remote device")
        elif self.execution.egress:
            raise ValueError("only HTTP providers may declare egress=true")
        return self


class PipelineDefinition(StrictModel):
    id: str
    version: str
    provider_id: str


class ProviderInvocation(StrictModel):
    """The canonical payload presented to a local or remote provider adapter."""

    provider_api: Literal[PROVIDER_API_VERSION] = PROVIDER_API_VERSION
    job_id: str
    source_mesh: ArtifactRef
    condition_manifest: ArtifactRef
    prompt: str
    seed: int | None = None
    quality_profile: str
    constraints: DetailConstraints
    provider_options: dict[str, Any] = Field(default_factory=dict)
    # Client-rendered condition views resolved to stored image/png artifacts.
    condition_images: dict[str, ArtifactRef] = Field(default_factory=dict)


class ProviderResult(StrictModel):
    provider_result_api: Literal[PROVIDER_RESULT_API_VERSION] = PROVIDER_RESULT_API_VERSION
    mesh_glb: ArtifactRef
    adherence_mode: str
    model_version: str
    actual_device: str
    timings_ms: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DetailBundle(StrictModel):
    """The model-independent result that the editor ultimately consumes."""

    source_mesh: ArtifactRef
    visual_mesh: ArtifactRef
    condition_manifest: ArtifactRef
    validation: GlbValidation
    provider: ProviderResult
    placement: PlacementManifest | None = None
    provenance: dict[str, Any]


class JobEvent(StrictModel):
    sequence: int
    timestamp: datetime
    kind: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class DetailJob(StrictModel):
    id: str
    status: JobStatus
    request: DetailJobCreate
    provider_id: str
    cache_key: str
    created_at: datetime
    updated_at: datetime
    cached_from: str | None = None
    cancellation_requested: bool = False
    result: DetailBundle | None = None
    error: dict[str, Any] | None = None


class MeshAssetUpload(StrictModel):
    asset: ArtifactRef
    validation: GlbValidation


class ConditionImageUpload(StrictModel):
    asset: ArtifactRef
