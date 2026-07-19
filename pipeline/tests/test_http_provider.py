from __future__ import annotations

import asyncio
import base64

from ai_detail_pipeline.artifacts import ArtifactStore
from ai_detail_pipeline.contracts import (
    DetailConstraints,
    ProviderCapabilities,
    ProviderExecution,
    ProviderInvocation,
    ProviderManifest,
)
from ai_detail_pipeline.providers.base import ProviderRunContext
from ai_detail_pipeline.providers.http import HttpProvider
from ai_detail_pipeline.resources import DeviceInfo

from .helpers import minimal_triangle_glb


def test_http_provider_attaches_the_condition_manifest(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    source = artifacts.put_bytes(minimal_triangle_glb(), "model/gltf-binary", filename="source.glb")
    conditions = artifacts.put_json({"condition_api": "mesh-conditions/v1"})
    manifest = ProviderManifest(
        id="remote",
        adapter="http",
        version="test",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt", "condition_manifest"],
            outputs=["mesh_glb"],
            adherence_modes=["direct_mesh"],
        ),
        execution=ProviderExecution(kind="http", devices=["remote"], egress=True),
        settings={"endpoint_env": "TEST_REMOTE_ENDPOINT"},
    )
    invocation = ProviderInvocation(
        job_id="job",
        source_mesh=source,
        condition_manifest=conditions,
        prompt="industrial seam",
        seed=42,
        quality_profile="test",
        constraints=DetailConstraints(),
    )
    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "provider_result_api": "detail-provider-result/v1",
                "mesh_glb_base64": base64.b64encode(minimal_triangle_glb()).decode("ascii"),
            }

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, _url: str, **kwargs: object) -> FakeResponse:
            captured.update(kwargs)
            return FakeResponse()

    monkeypatch.setenv("TEST_REMOTE_ENDPOINT", "https://provider.example.test/generate")
    monkeypatch.setattr("ai_detail_pipeline.providers.http.httpx.AsyncClient", FakeClient)
    context = ProviderRunContext(
        artifacts=artifacts,
        work_dir=tmp_path / "work",
        device=DeviceInfo("remote", "remote", "Remote provider"),
    )

    result = asyncio.run(HttpProvider(manifest).generate(invocation, context))

    files = captured["files"]
    assert files["source_mesh"][1] == minimal_triangle_glb()
    assert files["condition_manifest"][1] == artifacts.read_bytes(conditions.id)
    assert result.glb == minimal_triangle_glb()
