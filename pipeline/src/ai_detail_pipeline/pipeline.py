"""The provider-neutral artifact pipeline: validate -> condition -> generate -> validate."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from collections.abc import Callable
from typing import Any

from .artifacts import ArtifactStore
from .contracts import (
    CONDITION_API_VERSION,
    DetailBundle,
    DetailJob,
    GlbValidation,
    ProviderInvocation,
    ProviderResult,
)
from .errors import PipelineError
from .glb import is_within_envelope, is_within_unit_box, validate_glb
from .providers.base import ProviderRunContext
from .providers.registry import ProviderRegistry
from .resources import ResourceManager


CONDITION_COMPILER_VERSION = "0.1.0"


class ConditionCompiler:
    """Creates a stable mesh-condition artifact before any model-specific conversion.

    Render packs, SDFs, depth, and normal maps are intentionally referenced here rather
    than smuggled into a specific model API. Those deterministic processors can be added
    as independent stages later.
    """

    def __init__(self, artifacts: ArtifactStore) -> None:
        self.artifacts = artifacts

    def compile(self, job: DetailJob) -> tuple[GlbValidation, Any]:
        source = self.artifacts.read_bytes(job.request.asset_id)
        validation = validate_glb(source)
        if not validation.valid:
            raise PipelineError(
                "invalid_source_glb",
                "The selected source asset is not a valid GLB 2.0 file.",
                {"warnings": validation.warnings},
            )
        payload = {
            "condition_api": CONDITION_API_VERSION,
            "compiler_version": CONDITION_COMPILER_VERSION,
            "source_mesh": job.request.asset_id,
            "source_validation": validation.model_dump(mode="json"),
            "coordinate_space": job.request.constraints.coordinate_space,
            "placement": job.request.placement.model_dump(mode="json") if job.request.placement else None,
            "available_conditions": ["mesh_glb", "bounds"],
            "future_conditions": ["multiview_rgb", "depth", "normal", "mask", "sdf"],
        }
        condition = self.artifacts.put_json(
            payload,
            filename="mesh-conditions.json",
            metadata={"condition_api": CONDITION_API_VERSION, "compiler_version": CONDITION_COMPILER_VERSION},
        )
        return validation, condition


class PipelineEngine:
    def __init__(
        self,
        artifacts: ArtifactStore,
        registry: ProviderRegistry,
        resources: ResourceManager,
    ) -> None:
        self.artifacts = artifacts
        self.registry = registry
        self.resources = resources
        self.conditions = ConditionCompiler(artifacts)

    async def execute(
        self,
        job: DetailJob,
        pipeline_version: str,
        *,
        cancellation_requested: Callable[[], bool] | None = None,
        progress_reporter: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> DetailBundle:
        source_validation, condition_manifest = self.conditions.compile(job)
        manifest = self.registry.manifest(job.provider_id)
        required_inputs = {"mesh_glb", "prompt"}
        supported_inputs = set(manifest.capabilities.inputs)
        if not required_inputs.issubset(supported_inputs):
            raise PipelineError(
                "provider_capability_mismatch",
                f"Provider '{manifest.id}' cannot perform mesh-plus-text detail generation.",
                {"required": sorted(required_inputs), "supported": sorted(supported_inputs)},
            )
        if "mesh_glb" not in manifest.capabilities.outputs:
            raise PipelineError(
                "provider_capability_mismatch",
                f"Provider '{manifest.id}' cannot return a mesh GLB.",
                {"required_output": "mesh_glb", "supported": manifest.capabilities.outputs},
            )
        if job.request.condition_images and "condition_images" not in supported_inputs:
            raise PipelineError(
                "provider_capability_mismatch",
                f"Provider '{manifest.id}' does not accept client-supplied condition images.",
                {"required_input": "condition_images", "supported": sorted(supported_inputs)},
            )
        provider_options = job.request.provider_options.get(manifest.id, {})
        invocation = ProviderInvocation(
            job_id=job.id,
            source_mesh=self.artifacts.get_ref(job.request.asset_id),
            condition_manifest=condition_manifest,
            prompt=job.request.prompt,
            seed=job.request.seed,
            quality_profile=job.request.quality_profile,
            constraints=job.request.constraints,
            provider_options=provider_options,
            condition_images={
                view: self.artifacts.get_ref(image_id)
                for view, image_id in sorted(job.request.condition_images.items())
            },
        )
        work_dir = self.artifacts.jobs_dir / job.id / manifest.id
        start = perf_counter()
        async with self.resources.lease(manifest, progress_reporter=progress_reporter) as device:
            generated = await self.registry.provider(manifest.id).generate(
                invocation,
                ProviderRunContext(
                    artifacts=self.artifacts,
                    work_dir=work_dir,
                    device=device,
                    cancellation_requested=cancellation_requested,
                    progress_reporter=progress_reporter,
                ),
            )
        total_ms = round((perf_counter() - start) * 1000)

        if generated.adherence_mode not in manifest.capabilities.adherence_modes:
            raise PipelineError(
                "provider_protocol_error",
                f"Provider '{manifest.id}' returned undeclared adherence mode '{generated.adherence_mode}'.",
                {"declared": manifest.capabilities.adherence_modes},
            )
        output_validation = validate_glb(generated.glb)
        if not output_validation.valid:
            raise PipelineError(
                "invalid_provider_output",
                f"Provider '{manifest.id}' did not return a valid GLB 2.0 mesh.",
                {"warnings": output_validation.warnings},
            )
        if output_validation.has_node_transforms:
            raise PipelineError(
                "output_has_unbaked_node_transforms",
                "Generated mesh has node transforms, so local POSITION bounds cannot safely enforce the output envelope.",
                {"warnings": output_validation.warnings},
            )
        if (
            output_validation.triangle_count is not None
            and output_validation.triangle_count > job.request.constraints.max_triangles
        ):
            raise PipelineError(
                "output_triangle_budget_exceeded",
                "Generated mesh exceeds the requested triangle budget.",
                {
                    "triangle_count": output_validation.triangle_count,
                    "max_triangles": job.request.constraints.max_triangles,
                },
            )
        if output_validation.triangle_count is None:
            output_validation.warnings.append(
                "Triangle-budget validation was skipped because output primitive counts are unavailable."
            )
        if job.request.constraints.coordinate_space == "unit_box":
            # A source mesh may occupy only part of its selected AABB. Generated geometry
            # is constrained by that AABB, not by the source surface's tighter bounds.
            inside_envelope = is_within_unit_box(
                output_validation.bounds,
                job.request.constraints.envelope_padding,
            )
        else:
            inside_envelope = is_within_envelope(
                source_validation.bounds,
                output_validation.bounds,
                job.request.constraints.envelope_padding,
            )
        if inside_envelope is False:
            raise PipelineError(
                "output_outside_envelope",
                "Generated mesh exceeds the configured source-volume envelope.",
                {
                    "source_bounds": source_validation.bounds.model_dump() if source_validation.bounds else None,
                    "output_bounds": output_validation.bounds.model_dump() if output_validation.bounds else None,
                    "envelope_padding": job.request.constraints.envelope_padding,
                },
            )
        if inside_envelope is None:
            output_validation.warnings.append(
                "Envelope validation was skipped because source or output POSITION bounds are unavailable."
            )

        visual_mesh = self.artifacts.put_bytes(
            generated.glb,
            "model/gltf-binary",
            filename="detailed.glb",
            metadata={
                "job_id": job.id,
                "provider_id": manifest.id,
                "provider_version": generated.model_version,
                "adherence_mode": generated.adherence_mode,
            },
        )
        timings = dict(generated.timings_ms)
        timings.setdefault("orchestrator_provider_stage", total_ms)
        provider_result = ProviderResult(
            mesh_glb=visual_mesh,
            adherence_mode=generated.adherence_mode,
            model_version=generated.model_version,
            actual_device=device.id,
            timings_ms=timings,
            warnings=generated.warnings,
            metadata=generated.metadata,
        )
        provenance: dict[str, Any] = {
            "created_at": datetime.now(UTC).isoformat(),
            "pipeline_version": pipeline_version,
            "condition_compiler_version": CONDITION_COMPILER_VERSION,
            "source_sha256": job.request.asset_id,
            "provider_id": manifest.id,
            "provider_manifest_version": manifest.version,
            "provider_api": manifest.provider_api,
            "device": device.as_dict(),
            "envelope_validation": inside_envelope,
        }
        return DetailBundle(
            source_mesh=invocation.source_mesh,
            visual_mesh=visual_mesh,
            condition_manifest=condition_manifest,
            validation=output_validation,
            provider=provider_result,
            placement=job.request.placement,
            provenance=provenance,
        )
