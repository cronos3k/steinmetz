from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import pytest

from ai_detail_pipeline.artifacts import ArtifactStore
from ai_detail_pipeline.config import load_config
from ai_detail_pipeline.contracts import (
    DetailConstraints,
    ProviderCapabilities,
    ProviderExecution,
    ProviderInvocation,
    ProviderManifest,
)
from ai_detail_pipeline.errors import PipelineError, ProviderUnavailable
from ai_detail_pipeline.providers.base import ProviderRunContext
from ai_detail_pipeline.providers.comfyui import (
    COMFY_GATEWAY_API_VERSION,
    ComfyUiProvider,
)
from ai_detail_pipeline.resources import DeviceInfo

from .helpers import minimal_png, minimal_triangle_glb


def _manifest(**settings: object) -> ProviderManifest:
    return ProviderManifest(
        id="comfy-local",
        adapter="comfyui",
        version="comfy-gateway-build-test",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt", "condition_manifest"],
            outputs=["mesh_glb"],
            adherence_modes=["direct_mesh"],
        ),
        execution=ProviderExecution(
            kind="http",
            devices=["cuda:0"],
            exclusive_gpu=True,
            min_vram_mb=18_432,
        ),
        settings={
            "endpoint_env": "TEST_COMFY_GATEWAY_URL",
            "workflow_manifest": "comfy-detail-workflow/v1; build=test",
            "poll_interval_seconds": 0.1,
            "timeout_seconds": 60,
            **settings,
        },
    )


def _invocation(
    artifacts: ArtifactStore, condition_images: dict[str, bytes] | None = None
) -> ProviderInvocation:
    source = artifacts.put_bytes(minimal_triangle_glb(), "model/gltf-binary", filename="source.glb")
    conditions = artifacts.put_json({"condition_api": "mesh-conditions/v1"})
    return ProviderInvocation(
        job_id="local-job-123",
        source_mesh=source,
        condition_manifest=conditions,
        prompt="add restrained carved stone trim",
        seed=42,
        quality_profile="draft",
        constraints=DetailConstraints(),
        condition_images={
            view: artifacts.put_bytes(content, "image/png", filename=f"{view}.png")
            for view, content in (condition_images or {}).items()
        },
    )


class _FakeResponse:
    def __init__(self, payload: dict[str, object], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.content = json.dumps(payload).encode("utf-8")
        self.headers = {"content-length": str(len(self.content))}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"unexpected test status {self.status_code}")

    def json(self) -> dict[str, object]:
        return self._payload


def test_comfy_provider_submits_polls_and_returns_only_gateway_artifact_bytes(
    monkeypatch, tmp_path
) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(artifacts)
    requests: list[tuple[str, str, dict[str, object]]] = []
    statuses = iter(
        [
            {"gateway_api": COMFY_GATEWAY_API_VERSION, "job_id": "gateway-9", "status": "queued"},
            {"gateway_api": COMFY_GATEWAY_API_VERSION, "job_id": "gateway-9", "status": "running"},
            {
                "gateway_api": COMFY_GATEWAY_API_VERSION,
                "job_id": "gateway-9",
                "status": "succeeded",
                "result": {
                    "provider_result_api": "detail-provider-result/v1",
                    "mesh_glb_base64": base64.b64encode(minimal_triangle_glb()).decode("ascii"),
                    "adherence_mode": "direct_mesh",
                    "model_version": "gateway-workflow-test",
                },
            },
        ]
    )

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, **kwargs: object) -> _FakeResponse:
            requests.append(("POST", url, kwargs))
            assert url == "http://127.0.0.1:8188/v1/jobs"
            return _FakeResponse(
                {
                    "gateway_api": COMFY_GATEWAY_API_VERSION,
                    "job_id": "gateway-9",
                    "status": "queued",
                }
            )

        async def get(self, url: str, **kwargs: object) -> _FakeResponse:
            requests.append(("GET", url, kwargs))
            assert url == "http://127.0.0.1:8188/v1/jobs/gateway-9"
            return _FakeResponse(next(statuses))

    progress: list[tuple[str, str, dict[str, object]]] = []
    monkeypatch.setenv("TEST_COMFY_GATEWAY_URL", "http://127.0.0.1:8188")
    monkeypatch.setattr("ai_detail_pipeline.providers.comfyui.httpx.AsyncClient", FakeClient)
    context = ProviderRunContext(
        artifacts=artifacts,
        work_dir=tmp_path / "work",
        device=DeviceInfo("cuda:0", "cuda", "Test GPU"),
        progress_reporter=lambda kind, message, details: progress.append((kind, message, details)),
    )

    result = asyncio.run(ComfyUiProvider(_manifest()).generate(invocation, context))

    assert result.glb == minimal_triangle_glb()
    assert result.metadata["gateway_job_id"] == "gateway-9"
    assert result.metadata["workflow_manifest"] == "comfy-detail-workflow/v1; build=test"
    method, _, submitted = requests[0]
    assert method == "POST"
    submitted_files = dict(submitted["files"])
    assert submitted_files["source_mesh"][1] == minimal_triangle_glb()
    assert submitted_files["condition_manifest"][1] == artifacts.read_bytes(
        invocation.condition_manifest.id
    )
    assert json.loads(submitted["data"]["invocation"])["prompt"] == invocation.prompt
    assert submitted["data"]["workflow_manifest"] == "comfy-detail-workflow/v1; build=test"
    assert all("/prompt" not in url for _, url, _ in requests)
    assert [kind for kind, _, _ in progress] == [
        "provider_submitted",
        "provider_status",
        "provider_status",
        "provider_status",
    ]


def test_comfy_provider_forwards_condition_image_multipart_parts(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    front_png = minimal_png(b"front-render")
    right_png = minimal_png(b"right-render")
    invocation = _invocation(artifacts, condition_images={"right": right_png, "front": front_png})
    requests: list[tuple[str, str, dict[str, object]]] = []

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, **kwargs: object) -> _FakeResponse:
            requests.append(("POST", url, kwargs))
            return _FakeResponse(
                {
                    "gateway_api": COMFY_GATEWAY_API_VERSION,
                    "job_id": "gateway-views",
                    "status": "queued",
                }
            )

        async def get(self, url: str, **kwargs: object) -> _FakeResponse:
            requests.append(("GET", url, kwargs))
            return _FakeResponse(
                {
                    "gateway_api": COMFY_GATEWAY_API_VERSION,
                    "job_id": "gateway-views",
                    "status": "succeeded",
                    "result": {
                        "provider_result_api": "detail-provider-result/v1",
                        "mesh_glb_base64": base64.b64encode(minimal_triangle_glb()).decode("ascii"),
                        "adherence_mode": "direct_mesh",
                        "model_version": "gateway-workflow-test",
                    },
                }
            )

    monkeypatch.setenv("TEST_COMFY_GATEWAY_URL", "http://127.0.0.1:8188")
    monkeypatch.setattr("ai_detail_pipeline.providers.comfyui.httpx.AsyncClient", FakeClient)
    context = ProviderRunContext(
        artifacts=artifacts,
        work_dir=tmp_path / "work",
        device=DeviceInfo("cuda:0", "cuda", "Test GPU"),
    )

    result = asyncio.run(ComfyUiProvider(_manifest()).generate(invocation, context))

    assert result.glb == minimal_triangle_glb()
    method, _, submitted = requests[0]
    assert method == "POST"
    files = submitted["files"]
    assert dict(files)["source_mesh"][1] == minimal_triangle_glb()
    assert dict(files)["condition_manifest"][1] == artifacts.read_bytes(
        invocation.condition_manifest.id
    )
    assert [part for name, part in files if name == "condition_images"] == [
        ("front.png", front_png, "image/png"),
        ("right.png", right_png, "image/png"),
    ]
    submitted_invocation = json.loads(submitted["data"]["invocation"])
    assert submitted_invocation["condition_images"]["front"]["id"] == (
        invocation.condition_images["front"].id
    )


def test_comfy_provider_forwards_running_cancellation_to_gateway(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(artifacts)
    requests: list[tuple[str, str]] = []
    cancellation_checks = 0

    def cancellation_requested() -> bool:
        nonlocal cancellation_checks
        cancellation_checks += 1
        # Before submit and the first poll are allowed; the next loop observes the
        # cancellation that a user submitted while the remote worker was queued.
        return cancellation_checks >= 3

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, **_: object) -> _FakeResponse:
            requests.append(("POST", url))
            if url.endswith("/cancel"):
                return _FakeResponse({"accepted": True})
            return _FakeResponse(
                {
                    "gateway_api": COMFY_GATEWAY_API_VERSION,
                    "job_id": "gateway-cancel",
                    "status": "queued",
                }
            )

        async def get(self, url: str, **_: object) -> _FakeResponse:
            requests.append(("GET", url))
            return _FakeResponse(
                {
                    "gateway_api": COMFY_GATEWAY_API_VERSION,
                    "job_id": "gateway-cancel",
                    "status": "queued",
                }
            )

    progress: list[str] = []
    monkeypatch.setenv("TEST_COMFY_GATEWAY_URL", "http://localhost:8188")
    monkeypatch.setattr("ai_detail_pipeline.providers.comfyui.httpx.AsyncClient", FakeClient)
    context = ProviderRunContext(
        artifacts=artifacts,
        work_dir=tmp_path / "work",
        device=DeviceInfo("cuda:0", "cuda", "Test GPU"),
        cancellation_requested=cancellation_requested,
        progress_reporter=lambda kind, _message, _details: progress.append(kind),
    )

    with pytest.raises(PipelineError, match="forwarded") as captured:
        asyncio.run(ComfyUiProvider(_manifest()).generate(invocation, context))

    assert captured.value.code == "provider_cancelled"
    assert ("POST", "http://localhost:8188/v1/jobs/gateway-cancel/cancel") in requests
    assert "provider_cancel_forwarded" in progress


def test_comfy_provider_rejects_unconfigured_model_options_without_contacting_worker(
    monkeypatch, tmp_path
) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(artifacts).model_copy(
        update={"provider_options": {"checkpoint": "user-supplied"}}
    )
    monkeypatch.setenv("TEST_COMFY_GATEWAY_URL", "http://127.0.0.1:8188")
    context = ProviderRunContext(
        artifacts=artifacts,
        work_dir=tmp_path / "work",
        device=DeviceInfo("cuda:0", "cuda", "Test GPU"),
    )

    with pytest.raises(PipelineError, match="does not allow") as captured:
        asyncio.run(ComfyUiProvider(_manifest()).generate(invocation, context))

    assert captured.value.code == "provider_options_not_allowed"


def test_comfy_provider_never_allows_model_selection_options_in_configuration(tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    context = ProviderRunContext(
        artifacts=artifacts,
        work_dir=tmp_path / "work",
        device=DeviceInfo("cuda:0", "cuda", "Test GPU"),
    )

    with pytest.raises(ProviderUnavailable, match="cannot expose"):
        asyncio.run(
            ComfyUiProvider(_manifest(allowed_provider_options=["checkpoint_profile"])).generate(
                _invocation(artifacts), context
            )
        )


def test_comfyui_example_config_is_inactive_but_valid() -> None:
    root = Path(__file__).resolve().parents[1]

    config = load_config(root / "config.comfyui-gateway.example.toml")

    assert config.pipelines["default"].provider_id == "passthrough"
    assert config.providers["comfyui_local"].adapter == "comfyui"
    assert config.providers["comfyui_local"].execution.devices == ["cuda:0"]
    assert config.providers["comfyui_remote"].execution.egress is True


def test_wsl_trellis_comfy_config_gates_condition_images_to_the_gateway_provider() -> None:
    root = Path(__file__).resolve().parents[1]

    config = load_config(root / "config.wsl.trellis-comfy.toml")

    assert "condition_images" in config.providers["comfyui_local"].capabilities.inputs
    # The TRELLIS subprocess provider must keep rejecting client view renders.
    assert "condition_images" not in config.providers["trellis_variant"].capabilities.inputs
