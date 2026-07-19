"""Strict opt-in HTTP adapter for an approved proprietary provider.

The remote endpoint is expected to implement the versioned provider contract. It never
receives credentials from job data; those come from environment variables at runtime.
"""

from __future__ import annotations

import base64
import os
from time import perf_counter
from typing import Any

import httpx

from ..contracts import PROVIDER_RESULT_API_VERSION, ProviderInvocation
from ..errors import PipelineError, ProviderUnavailable
from .base import DetailProvider, GeneratedMesh, ProviderRunContext


class HttpProvider(DetailProvider):
    async def generate(
        self, invocation: ProviderInvocation, context: ProviderRunContext
    ) -> GeneratedMesh:
        endpoint_env = self.manifest.settings.get("endpoint_env")
        endpoint = os.environ.get(str(endpoint_env), "") if endpoint_env else ""
        if not endpoint:
            raise ProviderUnavailable(
                f"Provider '{self.manifest.id}' has no endpoint configured in its environment variable.",
                {"endpoint_env": endpoint_env},
            )
        headers: dict[str, str] = {}
        api_key_env = self.manifest.settings.get("api_key_env")
        if api_key_env and (api_key := os.environ.get(str(api_key_env))):
            headers["Authorization"] = f"Bearer {api_key}"
        source = context.artifacts.read_bytes(invocation.source_mesh.id)
        conditions = context.artifacts.read_bytes(invocation.condition_manifest.id)
        timeout_seconds = float(self.manifest.settings.get("timeout_seconds", 900))
        start = perf_counter()
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                response = await client.post(
                    endpoint,
                    headers=headers,
                    data={"invocation": invocation.model_dump_json()},
                    files={
                        "source_mesh": ("source.glb", source, "model/gltf-binary"),
                        "condition_manifest": (
                            "mesh-conditions.json",
                            conditions,
                            "application/json",
                        ),
                    },
                )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise PipelineError(
                "remote_provider_error",
                f"Remote provider '{self.manifest.id}' request failed: {exc}",
            ) from exc
        elapsed_ms = round((perf_counter() - start) * 1000)
        try:
            result: dict[str, Any] = response.json()
            if result.get("provider_result_api") != PROVIDER_RESULT_API_VERSION:
                raise ValueError("unsupported provider_result_api")
            mesh = base64.b64decode(result["mesh_glb_base64"], validate=True)
        except (ValueError, KeyError) as exc:
            raise PipelineError(
                "provider_protocol_error",
                f"Remote provider '{self.manifest.id}' returned an invalid result contract: {exc}",
            ) from exc
        timings = dict(result.get("timings_ms", {}))
        timings.setdefault("provider_total", elapsed_ms)
        return GeneratedMesh(
            glb=mesh,
            adherence_mode=str(result.get("adherence_mode", "unconstrained")),
            model_version=str(result.get("model_version", self.manifest.version)),
            timings_ms=timings,
            warnings=list(result.get("warnings", [])),
            metadata=dict(result.get("metadata", {})),
        )
