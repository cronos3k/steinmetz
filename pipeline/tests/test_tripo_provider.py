from __future__ import annotations

import asyncio
import json
import struct
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ai_detail_pipeline.api import create_app
from ai_detail_pipeline.artifacts import ArtifactStore
from ai_detail_pipeline.config import default_config, load_config
from ai_detail_pipeline.contracts import (
    DetailConstraints,
    PipelineDefinition,
    ProviderCapabilities,
    ProviderExecution,
    ProviderInvocation,
    ProviderManifest,
)
from ai_detail_pipeline.errors import PipelineError, ProviderUnavailable
from ai_detail_pipeline.providers.base import ProviderRunContext
from ai_detail_pipeline.providers.tripo import (
    TRIPO_UPLOAD_URL,
    TRIPO_V3_BASE_URL,
    TripoProvider,
    _scale_glb_positions,
)
from ai_detail_pipeline.resources import DeviceInfo

from .helpers import minimal_png, minimal_triangle_glb


_CREATE_URL = f"{TRIPO_V3_BASE_URL}/generation/multiview-to-model"
_MODEL_URL = "https://storage.example.test/results/model.glb?signature=abc"


def _manifest(**settings: object) -> ProviderManifest:
    return ProviderManifest(
        id="tripo-remote",
        adapter="tripo",
        version="tripo-test",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt", "condition_manifest", "condition_images"],
            outputs=["mesh_glb"],
            adherence_modes=["render_conditioned"],
        ),
        execution=ProviderExecution(kind="http", devices=["remote"], egress=True),
        settings={"poll_interval_seconds": 0.1, "timeout_seconds": 60, **settings},
    )


def _invocation(
    artifacts: ArtifactStore, condition_images: dict[str, bytes] | None = None
) -> ProviderInvocation:
    source = artifacts.put_bytes(minimal_triangle_glb(), "model/gltf-binary", filename="source.glb")
    conditions = artifacts.put_json({"condition_api": "mesh-conditions/v1"})
    return ProviderInvocation(
        job_id="local-job-tripo",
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


def _context(artifacts: ArtifactStore, tmp_path, **kwargs) -> ProviderRunContext:
    return ProviderRunContext(
        artifacts=artifacts,
        work_dir=tmp_path / "work",
        device=DeviceInfo("remote", "remote", "External provider"),
        **kwargs,
    )


class _FakeResponse:
    def __init__(
        self,
        payload: dict[str, object] | None = None,
        *,
        status_code: int = 200,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        if content is None:
            content = json.dumps(payload or {}).encode("utf-8")
        self._payload = payload
        self.status_code = status_code
        self.content = content
        self.headers = headers if headers is not None else {"content-length": str(len(content))}

    def json(self) -> dict[str, object]:
        if self._payload is None:
            raise ValueError("response is not JSON")
        return self._payload


class _ForbiddenClient:
    """Fails the test if the adapter touches the network at all."""

    def __init__(self, **_: object) -> None:
        raise AssertionError("the Tripo adapter must not create an HTTP client for this input")


def _positions_glb(positions: list[tuple[float, float, float]]) -> bytes:
    """A GLB whose BIN chunk holds real float32 POSITION data."""

    binary = b"".join(struct.pack("<fff", *position) for position in positions)
    lows = [min(p[i] for p in positions) for i in range(3)]
    highs = [max(p[i] for p in positions) for i in range(3)]
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(binary)}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC3",
                "min": lows,
                "max": highs,
            }
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    binary += b"\x00" * ((-len(binary)) % 4)
    body = (
        struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _decode_positions(glb: bytes) -> tuple[list[tuple[float, ...]], list[float], list[float]]:
    offset = 12
    chunks: dict[bytes, bytes] = {}
    while offset + 8 <= len(glb):
        length, kind = struct.unpack_from("<I4s", glb, offset)
        chunks[kind] = glb[offset + 8 : offset + 8 + length]
        offset += 8 + length
    document = json.loads(chunks[b"JSON"])
    accessor = document["accessors"][0]
    binary = chunks[b"BIN\x00"]
    positions = [
        struct.unpack_from("<fff", binary, index * 12) for index in range(accessor["count"])
    ]
    return positions, accessor["min"], accessor["max"]


def _happy_client(
    requests: list[tuple[str, str, dict[str, object]]],
    statuses,
    result_glb: bytes,
    *,
    result_headers: dict[str, str] | None = None,
):
    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, **kwargs: object) -> _FakeResponse:
            requests.append(("POST", url, kwargs))
            if url == TRIPO_UPLOAD_URL:
                filename = kwargs["files"]["file"][0]
                view = filename.removesuffix(".png")
                return _FakeResponse({"code": 0, "data": {"image_token": f"tok-{view}"}})
            assert url == _CREATE_URL
            return _FakeResponse({"code": 0, "data": {"task_id": "task-77"}})

        async def get(self, url: str, **kwargs: object) -> _FakeResponse:
            requests.append(("GET", url, kwargs))
            if url == f"{TRIPO_V3_BASE_URL}/tasks/task-77":
                return _FakeResponse(next(statuses))
            assert url == _MODEL_URL
            return _FakeResponse(content=result_glb, headers=result_headers)

    return FakeClient


def _status_sequence() -> list[dict[str, object]]:
    return [
        {"code": 0, "data": {"task_id": "task-77", "status": "queued"}},
        {"code": 0, "data": {"task_id": "task-77", "status": "running", "progress": 40}},
        {
            "code": 0,
            "data": {
                "task_id": "task-77",
                "status": "success",
                "output": {"model_url": _MODEL_URL},
            },
        },
    ]


def test_tripo_provider_uploads_creates_polls_and_downloads(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    front_png = minimal_png(b"front-render")
    right_png = minimal_png(b"right-render")
    invocation = _invocation(artifacts, condition_images={"right": right_png, "front": front_png})
    requests: list[tuple[str, str, dict[str, object]]] = []
    result_glb = minimal_triangle_glb()
    client = _happy_client(requests, iter(_status_sequence()), result_glb)

    progress: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setenv("MESHDETAIL_TRIPO_API_KEY", "test-key")
    monkeypatch.setattr("ai_detail_pipeline.providers.tripo.httpx.AsyncClient", client)
    context = _context(
        artifacts,
        tmp_path,
        progress_reporter=lambda kind, _message, details: progress.append((kind, details)),
    )

    result = asyncio.run(TripoProvider(_manifest()).generate(invocation, context))

    assert result.glb == result_glb
    assert result.adherence_mode == "render_conditioned"
    assert result.model_version == "tripo/v3.1-20260211"
    assert result.metadata["tripo_task_id"] == "task-77"
    assert result.metadata["condition_views"] == ["front", "right"]
    assert "provider_total" in result.timings_ms
    assert any("prompt was not transmitted" in warning for warning in result.warnings)

    # Upload requests: front first (slot order), each authenticated, PNG bytes intact.
    uploads = [(url, kwargs) for method, url, kwargs in requests if url == TRIPO_UPLOAD_URL]
    assert [kwargs["files"]["file"][0] for _, kwargs in uploads] == ["front.png", "right.png"]
    assert uploads[0][1]["files"]["file"][1] == front_png
    assert uploads[1][1]["files"]["file"][1] == right_png
    assert all(
        kwargs["headers"]["Authorization"] == "Bearer test-key" for _, kwargs in uploads
    )

    # Task creation: exact 4-slot body proven schema-valid by live probing; the
    # job's triangle budget travels as Tripo's face_limit (the first live run
    # returned 1.43M triangles without it).
    creation = next(kwargs for method, url, kwargs in requests if url == _CREATE_URL)
    assert creation["json"] == {
        "model": "v3.1-20260211",
        "files": [
            {"type": "png", "file_token": "tok-front"},
            {},
            {},
            {"type": "png", "file_token": "tok-right"},
        ],
        "face_limit": 500_000,
    }
    assert creation["headers"]["Authorization"] == "Bearer test-key"

    # Polling is authenticated; the signed-URL download must NOT carry the key.
    polls = [kwargs for method, url, kwargs in requests if url.endswith("/tasks/task-77")]
    assert len(polls) == 3
    assert all(kwargs["headers"]["Authorization"] == "Bearer test-key" for kwargs in polls)
    download = next(kwargs for method, url, kwargs in requests if url == _MODEL_URL)
    assert "headers" not in download

    assert [kind for kind, _ in progress] == [
        "provider_condition_uploaded",
        "provider_condition_uploaded",
        "provider_submitted",
        "provider_status",
        "provider_status",
        "provider_status",
    ]


def test_tripo_provider_maps_insufficient_credit_to_clean_error(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(
        artifacts,
        condition_images={"front": minimal_png(b"f"), "right": minimal_png(b"r")},
    )

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, url: str, **kwargs: object) -> _FakeResponse:
            if url == TRIPO_UPLOAD_URL:
                return _FakeResponse({"code": 0, "data": {"image_token": "tok"}})
            return _FakeResponse(
                {
                    "code": 2010,
                    "status": "error",
                    "message": "You don't have enough credit to create this task",
                },
                status_code=403,
            )

        async def get(self, url: str, **kwargs: object) -> _FakeResponse:
            raise AssertionError("no polling should happen after a rejected task creation")

    monkeypatch.setenv("MESHDETAIL_TRIPO_API_KEY", "test-key")
    monkeypatch.setattr("ai_detail_pipeline.providers.tripo.httpx.AsyncClient", FakeClient)

    with pytest.raises(PipelineError, match="enough credit") as captured:
        asyncio.run(
            TripoProvider(_manifest()).generate(invocation, _context(artifacts, tmp_path))
        )

    assert captured.value.code == "tripo_insufficient_credit"
    assert captured.value.details["tripo_code"] == 2010


def test_tripo_provider_maps_failed_task_to_clean_error(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(
        artifacts,
        condition_images={"front": minimal_png(b"f"), "left": minimal_png(b"l")},
    )
    requests: list[tuple[str, str, dict[str, object]]] = []
    statuses = iter(
        [
            {"code": 0, "data": {"task_id": "task-77", "status": "running"}},
            {"code": 0, "data": {"task_id": "task-77", "status": "failed"}},
        ]
    )
    client = _happy_client(requests, statuses, b"")

    monkeypatch.setenv("MESHDETAIL_TRIPO_API_KEY", "test-key")
    monkeypatch.setattr("ai_detail_pipeline.providers.tripo.httpx.AsyncClient", client)

    with pytest.raises(PipelineError) as captured:
        asyncio.run(
            TripoProvider(_manifest()).generate(invocation, _context(artifacts, tmp_path))
        )

    assert captured.value.code == "tripo_task_failed"
    assert captured.value.details["tripo_status"] == "failed"


def test_tripo_provider_requires_a_front_condition_view(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(artifacts, condition_images={"right": minimal_png(b"r")})
    monkeypatch.setenv("MESHDETAIL_TRIPO_API_KEY", "test-key")
    monkeypatch.setattr("ai_detail_pipeline.providers.tripo.httpx.AsyncClient", _ForbiddenClient)

    with pytest.raises(PipelineError) as captured:
        asyncio.run(
            TripoProvider(_manifest()).generate(invocation, _context(artifacts, tmp_path))
        )

    assert captured.value.code == "tripo_condition_images_missing"


def test_tripo_provider_requires_a_second_mappable_view(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    # top has no Tripo slot, so front is effectively alone and Tripo would 400.
    invocation = _invocation(
        artifacts,
        condition_images={"front": minimal_png(b"f"), "top": minimal_png(b"t")},
    )
    monkeypatch.setenv("MESHDETAIL_TRIPO_API_KEY", "test-key")
    monkeypatch.setattr("ai_detail_pipeline.providers.tripo.httpx.AsyncClient", _ForbiddenClient)

    with pytest.raises(PipelineError) as captured:
        asyncio.run(
            TripoProvider(_manifest()).generate(invocation, _context(artifacts, tmp_path))
        )

    assert captured.value.code == "tripo_insufficient_views"


def test_tripo_provider_cancellation_is_local_only(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(
        artifacts,
        condition_images={"front": minimal_png(b"f"), "right": minimal_png(b"r")},
    )
    requests: list[tuple[str, str, dict[str, object]]] = []
    statuses = iter(
        [
            {"code": 0, "data": {"task_id": "task-77", "status": "queued"}},
            {"code": 0, "data": {"task_id": "task-77", "status": "queued"}},
        ]
    )
    client = _happy_client(requests, statuses, b"")
    cancellation_checks = 0

    def cancellation_requested() -> bool:
        nonlocal cancellation_checks
        cancellation_checks += 1
        # Initial check, two upload checks, and the first poll iteration pass;
        # the second poll iteration observes the user's cancellation.
        return cancellation_checks >= 5

    progress: list[str] = []
    monkeypatch.setenv("MESHDETAIL_TRIPO_API_KEY", "test-key")
    monkeypatch.setattr("ai_detail_pipeline.providers.tripo.httpx.AsyncClient", client)
    context = _context(
        artifacts,
        tmp_path,
        cancellation_requested=cancellation_requested,
        progress_reporter=lambda kind, _message, _details: progress.append(kind),
    )

    with pytest.raises(PipelineError) as captured:
        asyncio.run(TripoProvider(_manifest()).generate(invocation, context))

    assert captured.value.code == "provider_cancelled"
    assert "provider_cancel_local_only" in progress
    # Probed live: v3 has no cancel/delete endpoint, so nothing may be forwarded.
    assert all("cancel" not in url for _method, url, _kwargs in requests)


def test_tripo_provider_applies_output_scale_to_positions(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(
        artifacts,
        condition_images={"front": minimal_png(b"f"), "right": minimal_png(b"r")},
    )
    requests: list[tuple[str, str, dict[str, object]]] = []
    result_glb = _positions_glb([(1.0, -2.0, 3.0), (0.5, 0.25, -1.0), (-4.0, 2.0, 8.0)])
    client = _happy_client(requests, iter(_status_sequence()), result_glb)

    monkeypatch.setenv("MESHDETAIL_TRIPO_API_KEY", "test-key")
    monkeypatch.setattr("ai_detail_pipeline.providers.tripo.httpx.AsyncClient", client)

    result = asyncio.run(
        TripoProvider(_manifest(output_scale=0.5)).generate(
            invocation, _context(artifacts, tmp_path)
        )
    )

    positions, minimum, maximum = _decode_positions(result.glb)
    assert positions == [(0.5, -1.0, 1.5), (0.25, 0.125, -0.5), (-2.0, 1.0, 4.0)]
    assert minimum == [-2.0, -1.0, -0.5]
    assert maximum == [0.5, 1.0, 4.0]
    assert result.metadata["output_scale"] == 0.5
    magic, version, declared = struct.unpack_from("<4sII", result.glb, 0)
    assert magic == b"glTF" and version == 2 and declared == len(result.glb)


def test_scale_glb_positions_fails_closed_on_non_float32_positions() -> None:
    glb = _positions_glb([(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (3.0, 3.0, 3.0)])
    # Corrupt the accessor to declare non-float32 data.
    tampered = glb.replace(b'"componentType":5126', b'"componentType":5123')

    with pytest.raises(PipelineError) as captured:
        _scale_glb_positions(tampered, 0.5)

    assert captured.value.code == "tripo_invalid_result_glb"


def test_tripo_provider_rejects_oversized_results(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(
        artifacts,
        condition_images={"front": minimal_png(b"f"), "right": minimal_png(b"r")},
    )
    requests: list[tuple[str, str, dict[str, object]]] = []
    client = _happy_client(
        requests,
        iter(_status_sequence()),
        b"tiny",
        result_headers={"content-length": str(8 * 1024 * 1024)},
    )

    monkeypatch.setenv("MESHDETAIL_TRIPO_API_KEY", "test-key")
    monkeypatch.setattr("ai_detail_pipeline.providers.tripo.httpx.AsyncClient", client)

    with pytest.raises(PipelineError) as captured:
        asyncio.run(
            TripoProvider(_manifest(max_result_mb=1)).generate(
                invocation, _context(artifacts, tmp_path)
            )
        )

    assert captured.value.code == "tripo_result_too_large"


def test_tripo_provider_rejects_unpinned_models(monkeypatch, tmp_path) -> None:
    artifacts = ArtifactStore(tmp_path / "data")
    invocation = _invocation(
        artifacts,
        condition_images={"front": minimal_png(b"f"), "right": minimal_png(b"r")},
    )
    monkeypatch.setenv("MESHDETAIL_TRIPO_API_KEY", "test-key")
    monkeypatch.setattr("ai_detail_pipeline.providers.tripo.httpx.AsyncClient", _ForbiddenClient)

    with pytest.raises(ProviderUnavailable, match="allowed models"):
        asyncio.run(
            TripoProvider(_manifest(model="v9.9-experimental")).generate(
                invocation, _context(artifacts, tmp_path)
            )
        )


def test_tripo_manifest_cannot_bypass_remote_egress_discipline() -> None:
    with pytest.raises(ValidationError, match="egress=true"):
        _manifest_with_execution(ProviderExecution(kind="http", devices=["remote"], egress=False))
    with pytest.raises(ValidationError, match="devices="):
        _manifest_with_execution(ProviderExecution(kind="http", devices=["cuda:0"], egress=True))
    with pytest.raises(ValidationError, match="execution.kind='http'"):
        _manifest_with_execution(ProviderExecution(kind="in_process", devices=["remote"], egress=False))


def _manifest_with_execution(execution: ProviderExecution) -> ProviderManifest:
    return ProviderManifest(
        id="tripo-remote",
        adapter="tripo",
        version="tripo-test",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt"],
            outputs=["mesh_glb"],
            adherence_modes=["render_conditioned"],
        ),
        execution=execution,
    )


def _tripo_app_config(tmp_path):
    base = default_config(tmp_path / "data")
    provider = _manifest()
    return replace(
        base,
        providers={provider.id: provider},
        pipelines={
            "default": PipelineDefinition(id="default", version="test", provider_id=provider.id)
        },
    )


def test_service_rejects_local_only_jobs_for_the_remote_tripo_provider(tmp_path) -> None:
    with TestClient(create_app(_tripo_app_config(tmp_path))) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={"glb": ("selection.glb", minimal_triangle_glb(), "model/gltf-binary")},
        )
        assert upload.status_code == 201, upload.text
        asset_id = upload.json()["asset"]["id"]

        rejected = client.post(
            "/v1/detail-jobs",
            json={"asset_id": asset_id, "prompt": "carved trim"},
        )
        assert rejected.status_code == 403, rejected.text
        assert rejected.json()["detail"]["code"] == "remote_egress_not_allowed"

        # An explicit opt-in passes the gate and is accepted for execution.
        accepted = client.post(
            "/v1/detail-jobs",
            json={
                "asset_id": asset_id,
                "prompt": "carved trim",
                "routing": {"mode": "allow_remote"},
            },
        )
        assert accepted.status_code == 202, accepted.text


def test_wsl_trellis_comfy_config_declares_the_remote_tripo_provider() -> None:
    root = Path(__file__).resolve().parents[1]

    config = load_config(root / "config.wsl.trellis-comfy.toml")

    tripo = config.providers["tripo_remote"]
    assert tripo.adapter == "tripo"
    assert tripo.execution.kind == "http"
    assert tripo.execution.egress is True
    assert tripo.execution.devices == ["remote"]
    # A remote job must never contend for the local CUDA lease.
    assert tripo.execution.exclusive_gpu is False
    assert tripo.execution.min_vram_mb == 0
    assert tripo.settings["model"] == "v3.1-20260211"
    assert tripo.settings["api_key_env"] == "MESHDETAIL_TRIPO_API_KEY"
    assert "condition_images" in tripo.capabilities.inputs
    assert tripo.capabilities.adherence_modes == ["render_conditioned"]
    assert config.pipelines["tripo"].provider_id == "tripo_remote"
    # The default pipeline stays local.
    assert config.pipelines["default"].provider_id == "trellis_variant"
