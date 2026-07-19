"""Opt-in adapter for a versioned ComfyUI detail-gateway worker.

This adapter intentionally does *not* call ComfyUI's mutable ``/prompt`` API from the
orchestrator.  A small gateway next to ComfyUI owns workflow JSON, custom nodes,
checkpoint/quantization choices, and Comfy queue mechanics.  The gateway exposes the
stable, artifact-only protocol below while the public editor/API remains model-neutral.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import math
import os
from time import monotonic, perf_counter
from typing import Any, Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..contracts import PROVIDER_RESULT_API_VERSION, ProviderInvocation
from ..errors import PipelineError, ProviderUnavailable
from .base import DetailProvider, GeneratedMesh, ProviderRunContext


COMFY_GATEWAY_API_VERSION = "comfy-detail-gateway/v1"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_MODEL_SELECTION_OPTION_MARKERS = (
    "checkpoint",
    "model",
    "quant",
    "precision",
    "device",
    "gpu",
    "endpoint",
    "url",
    "token",
    "secret",
)


class _GatewaySubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gateway_api: Literal[COMFY_GATEWAY_API_VERSION]
    job_id: str = Field(min_length=1, max_length=256)
    status: Literal["queued", "running"] = "queued"


class _GatewayResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider_result_api: Literal[PROVIDER_RESULT_API_VERSION]
    mesh_glb_base64: str = Field(min_length=1)
    adherence_mode: str = Field(default="unconstrained", min_length=1, max_length=128)
    model_version: str = Field(default="unknown", min_length=1, max_length=512)
    timings_ms: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class _GatewayStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gateway_api: Literal[COMFY_GATEWAY_API_VERSION]
    job_id: str = Field(min_length=1, max_length=256)
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    message: str | None = Field(default=None, max_length=2_000)
    result: _GatewayResult | None = None
    error: dict[str, Any] | None = None


def _numeric_setting(
    settings: dict[str, Any], name: str, default: float, *, minimum: float, maximum: float
) -> float:
    raw = settings.get(name, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ProviderUnavailable(f"ComfyUI setting '{name}' must be a number.")
    value = float(raw)
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ProviderUnavailable(
            f"ComfyUI setting '{name}' must be between {minimum:g} and {maximum:g}."
        )
    return value


def _safe_error_message(value: Any, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    return value[:2_000] or fallback


class ComfyUiProvider(DetailProvider):
    """Submit, poll, and cooperatively cancel a gateway-owned ComfyUI workflow."""

    def _gateway_base_url(self) -> str:
        endpoint_env = self.manifest.settings.get("endpoint_env")
        if not isinstance(endpoint_env, str) or not endpoint_env:
            raise ProviderUnavailable(
                f"ComfyUI provider '{self.manifest.id}' requires an endpoint_env setting."
            )
        endpoint = os.environ.get(endpoint_env, "")
        if not endpoint:
            raise ProviderUnavailable(
                f"ComfyUI provider '{self.manifest.id}' has no gateway URL in its environment.",
                {"endpoint_env": endpoint_env},
            )
        try:
            parsed = httpx.URL(endpoint)
        except (TypeError, ValueError) as exc:
            raise ProviderUnavailable("ComfyUI gateway URL is invalid.") from exc
        if parsed.scheme not in {"http", "https"} or not parsed.host:
            raise ProviderUnavailable("ComfyUI gateway URL must be an absolute HTTP(S) URL.")
        if parsed.query or parsed.fragment:
            raise ProviderUnavailable("ComfyUI gateway URL must not contain a query or fragment.")

        host = parsed.host.lower()
        if self.manifest.execution.egress:
            if parsed.scheme != "https":
                raise ProviderUnavailable("Remote ComfyUI gateway URLs must use HTTPS.")
        elif host not in _LOOPBACK_HOSTS:
            raise ProviderUnavailable(
                "Local ComfyUI gateway URL must use a loopback host; mark a remote worker with egress=true."
            )
        return str(parsed).rstrip("/")

    def _workflow_manifest(self) -> str:
        value = self.manifest.settings.get("workflow_manifest")
        if not isinstance(value, str) or not value or len(value) > 4_096:
            raise ProviderUnavailable(
                f"ComfyUI provider '{self.manifest.id}' requires a bounded workflow_manifest string."
            )
        return value

    def _allowed_options(self, invocation: ProviderInvocation) -> None:
        configured = self.manifest.settings.get("allowed_provider_options", [])
        if not isinstance(configured, list) or not all(
            isinstance(option, str) and option for option in configured
        ):
            raise ProviderUnavailable("ComfyUI allowed_provider_options must be an array of strings.")
        unsafe_configuration = sorted(
            option
            for option in configured
            if any(marker in option.casefold() for marker in _MODEL_SELECTION_OPTION_MARKERS)
        )
        if unsafe_configuration:
            raise ProviderUnavailable(
                "ComfyUI allowed_provider_options cannot expose model, checkpoint, quantization, "
                "endpoint, or GPU selection.",
                {"unsafe_options": unsafe_configuration},
            )
        unexpected = sorted(set(invocation.provider_options) - set(configured))
        if unexpected:
            raise PipelineError(
                "provider_options_not_allowed",
                "This ComfyUI provider does not allow one or more requested provider options.",
                {"unexpected": unexpected, "allowed": configured},
            )

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        api_key_env = self.manifest.settings.get("api_key_env")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env):
            raise ProviderUnavailable("ComfyUI api_key_env must be a non-empty string when set.")
        if api_key_env and (api_key := os.environ.get(api_key_env)):
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    @staticmethod
    def _response_json(response: httpx.Response, maximum_bytes: int) -> dict[str, Any]:
        headers = getattr(response, "headers", {})
        declared_length = headers.get("content-length") if hasattr(headers, "get") else None
        if declared_length:
            try:
                content_length = int(declared_length)
                if content_length < 0:
                    raise ValueError
                if content_length > maximum_bytes:
                    raise PipelineError(
                        "comfy_gateway_response_too_large",
                        "ComfyUI gateway response exceeds the configured result limit.",
                    )
            except ValueError:
                raise PipelineError("provider_protocol_error", "ComfyUI gateway sent an invalid Content-Length.")
        try:
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise PipelineError(
                "comfy_gateway_error",
                "ComfyUI gateway returned an unsuccessful response.",
                {"status_code": getattr(response, "status_code", None)},
            ) from exc
        content = getattr(response, "content", b"")
        if isinstance(content, (bytes, bytearray)) and len(content) > maximum_bytes:
            raise PipelineError(
                "comfy_gateway_response_too_large",
                "ComfyUI gateway response exceeds the configured result limit.",
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise PipelineError("provider_protocol_error", "ComfyUI gateway did not return JSON.") from exc
        if not isinstance(payload, dict):
            raise PipelineError("provider_protocol_error", "ComfyUI gateway returned a non-object JSON payload.")
        return payload

    @staticmethod
    def _submission_url(base_url: str) -> str:
        return f"{base_url}/v1/jobs"

    @staticmethod
    def _job_url(base_url: str, gateway_job_id: str) -> str:
        return f"{base_url}/v1/jobs/{quote(gateway_job_id, safe='')}"

    async def _forward_cancel(
        self,
        client: httpx.AsyncClient,
        cancel_url: str,
        headers: dict[str, str],
        gateway_job_id: str,
        context: ProviderRunContext,
        reason: str,
    ) -> None:
        try:
            response = await client.post(cancel_url, headers=headers, json={"reason": reason})
            response.raise_for_status()
        except (httpx.HTTPError, TimeoutError) as exc:
            context.report_progress(
                "provider_cancel_forward_failed",
                "Cancellation was recorded locally but could not be forwarded to the ComfyUI gateway.",
                {"gateway_job_id": gateway_job_id, "error_type": type(exc).__name__},
            )
            return
        context.report_progress(
            "provider_cancel_forwarded",
            "Cancellation was forwarded to the ComfyUI gateway.",
            {"gateway_job_id": gateway_job_id},
        )

    async def generate(
        self, invocation: ProviderInvocation, context: ProviderRunContext
    ) -> GeneratedMesh:
        self._allowed_options(invocation)
        if context.is_cancellation_requested():
            raise PipelineError("provider_cancelled", "Job was cancelled before ComfyUI submission.")

        base_url = self._gateway_base_url()
        workflow_manifest = self._workflow_manifest()
        headers = self._headers()
        headers["Idempotency-Key"] = invocation.job_id
        headers["X-Meshdetail-Provider-API"] = invocation.provider_api

        timeout_seconds = _numeric_setting(
            self.manifest.settings, "timeout_seconds", 1_800, minimum=1, maximum=86_400
        )
        poll_interval_seconds = _numeric_setting(
            self.manifest.settings, "poll_interval_seconds", 1, minimum=0.1, maximum=60
        )
        request_timeout_seconds = _numeric_setting(
            self.manifest.settings,
            "request_timeout_seconds",
            min(timeout_seconds, 30),
            minimum=1,
            maximum=300,
        )
        max_result_mb = _numeric_setting(
            self.manifest.settings, "max_result_mb", 256, minimum=1, maximum=2_048
        )
        max_result_bytes = int(max_result_mb * 1024 * 1024)
        # JSON/base64 overhead plus a small, bounded protocol envelope.
        max_response_bytes = (max_result_bytes * 4 + 2) // 3 + 1_048_576

        source = context.artifacts.read_bytes(invocation.source_mesh.id)
        conditions = context.artifacts.read_bytes(invocation.condition_manifest.id)
        # Multipart parts are a sequence because every client-rendered view is
        # forwarded under the single repeated "condition_images" field name.
        files: list[tuple[str, tuple[str, bytes, str]]] = [
            ("source_mesh", ("source.glb", source, "model/gltf-binary")),
            ("condition_manifest", ("mesh-conditions.json", conditions, "application/json")),
        ]
        for view in sorted(invocation.condition_images):
            files.append(
                (
                    "condition_images",
                    (
                        f"{view}.png",
                        context.artifacts.read_bytes(invocation.condition_images[view].id),
                        "image/png",
                    ),
                )
            )
        start = perf_counter()
        deadline = monotonic() + timeout_seconds
        try:
            async with httpx.AsyncClient(
                timeout=request_timeout_seconds,
                follow_redirects=False,
            ) as client:
                try:
                    submission_response = await client.post(
                        self._submission_url(base_url),
                        headers=headers,
                        data={
                            "invocation": invocation.model_dump_json(),
                            "workflow_manifest": workflow_manifest,
                        },
                        files=files,
                    )
                except (httpx.HTTPError, TimeoutError) as exc:
                    raise PipelineError(
                        "comfy_gateway_unreachable",
                        "ComfyUI gateway submission request failed.",
                    ) from exc
                try:
                    submission = _GatewaySubmission.model_validate(
                        self._response_json(submission_response, max_response_bytes)
                    )
                except ValidationError as exc:
                    raise PipelineError(
                        "provider_protocol_error",
                        "ComfyUI gateway returned an invalid submission response.",
                    ) from exc

                gateway_job_id = submission.job_id
                job_url = self._job_url(base_url, gateway_job_id)
                context.report_progress(
                    "provider_submitted",
                    "ComfyUI gateway accepted the provider job.",
                    {"gateway_job_id": gateway_job_id, "gateway_status": submission.status},
                )
                last_status: str | None = None

                while True:
                    if context.is_cancellation_requested():
                        await self._forward_cancel(
                            client,
                            f"{job_url}/cancel",
                            headers,
                            gateway_job_id,
                            context,
                            "local_job_cancelled",
                        )
                        raise PipelineError(
                            "provider_cancelled",
                            "Job cancellation was forwarded to the ComfyUI gateway.",
                            {"gateway_job_id": gateway_job_id},
                        )
                    if monotonic() >= deadline:
                        await self._forward_cancel(
                            client,
                            f"{job_url}/cancel",
                            headers,
                            gateway_job_id,
                            context,
                            "provider_timeout",
                        )
                        raise PipelineError(
                            "provider_timeout",
                            f"ComfyUI provider '{self.manifest.id}' exceeded {timeout_seconds:g} seconds.",
                            {"gateway_job_id": gateway_job_id},
                        )
                    try:
                        status_response = await client.get(job_url, headers=headers)
                    except (httpx.HTTPError, TimeoutError) as exc:
                        raise PipelineError(
                            "comfy_gateway_unreachable",
                            "ComfyUI gateway status request failed.",
                            {"gateway_job_id": gateway_job_id},
                        ) from exc
                    try:
                        status = _GatewayStatus.model_validate(
                            self._response_json(status_response, max_response_bytes)
                        )
                    except ValidationError as exc:
                        raise PipelineError(
                            "provider_protocol_error",
                            "ComfyUI gateway returned an invalid status response.",
                            {"gateway_job_id": gateway_job_id},
                        ) from exc
                    if status.job_id != gateway_job_id:
                        raise PipelineError(
                            "provider_protocol_error",
                            "ComfyUI gateway status response referred to a different job.",
                            {"gateway_job_id": gateway_job_id},
                        )
                    if status.status != last_status:
                        context.report_progress(
                            "provider_status",
                            f"ComfyUI gateway job is {status.status}.",
                            {"gateway_job_id": gateway_job_id, "gateway_status": status.status},
                        )
                        last_status = status.status

                    if status.status == "succeeded":
                        if status.result is None:
                            raise PipelineError(
                                "provider_protocol_error",
                                "ComfyUI gateway marked a job succeeded without a result artifact.",
                                {"gateway_job_id": gateway_job_id},
                            )
                        encoded = status.result.mesh_glb_base64
                        max_encoded_length = ((max_result_bytes + 2) // 3) * 4
                        if len(encoded) > max_encoded_length:
                            raise PipelineError(
                                "comfy_gateway_result_too_large",
                                "ComfyUI gateway result exceeds the configured GLB limit.",
                                {"gateway_job_id": gateway_job_id, "max_result_mb": max_result_mb},
                            )
                        try:
                            mesh = base64.b64decode(encoded, validate=True)
                        except (binascii.Error, ValueError) as exc:
                            raise PipelineError(
                                "provider_protocol_error",
                                "ComfyUI gateway result contains invalid base64 GLB data.",
                                {"gateway_job_id": gateway_job_id},
                            ) from exc
                        if len(mesh) > max_result_bytes:
                            raise PipelineError(
                                "comfy_gateway_result_too_large",
                                "ComfyUI gateway result exceeds the configured GLB limit.",
                                {"gateway_job_id": gateway_job_id, "max_result_mb": max_result_mb},
                            )
                        timings = dict(status.result.timings_ms)
                        timings.setdefault("provider_total", round((perf_counter() - start) * 1000))
                        metadata = dict(status.result.metadata)
                        metadata.setdefault("gateway_api", COMFY_GATEWAY_API_VERSION)
                        metadata.setdefault("gateway_job_id", gateway_job_id)
                        metadata.setdefault("workflow_manifest", workflow_manifest)
                        return GeneratedMesh(
                            glb=mesh,
                            adherence_mode=status.result.adherence_mode,
                            model_version=status.result.model_version,
                            timings_ms=timings,
                            warnings=list(status.result.warnings),
                            metadata=metadata,
                        )
                    if status.status == "failed":
                        error = status.error or {}
                        raise PipelineError(
                            "comfy_gateway_job_failed",
                            _safe_error_message(
                                error.get("message") if isinstance(error, dict) else None,
                                status.message or "ComfyUI gateway reported a failed job.",
                            ),
                            {
                                "gateway_job_id": gateway_job_id,
                                "gateway_code": error.get("code")
                                if isinstance(error, dict) and isinstance(error.get("code"), str)
                                else None,
                            },
                        )
                    if status.status == "cancelled":
                        raise PipelineError(
                            "provider_cancelled",
                            status.message or "ComfyUI gateway cancelled the provider job.",
                            {"gateway_job_id": gateway_job_id},
                        )
                    await asyncio.sleep(min(poll_interval_seconds, max(0.0, deadline - monotonic())))
        except asyncio.CancelledError:
            # Service shutdown cancels the local task. The existing durable restart
            # semantics handle the local job; a future gateway health worker may
            # reconcile remote jobs after restart.
            raise
