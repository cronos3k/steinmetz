"""Deterministic baseline provider used to prove lifecycle, caching, and placement."""

from __future__ import annotations

from ..contracts import ProviderInvocation
from .base import DetailProvider, GeneratedMesh, ProviderRunContext


class PassthroughProvider(DetailProvider):
    async def generate(
        self, invocation: ProviderInvocation, context: ProviderRunContext
    ) -> GeneratedMesh:
        source = context.artifacts.read_bytes(invocation.source_mesh.id)
        return GeneratedMesh(
            glb=source,
            adherence_mode="direct_mesh",
            model_version=self.manifest.version,
            metadata={"baseline": "passthrough", "note": "No generative model was loaded."},
        )

