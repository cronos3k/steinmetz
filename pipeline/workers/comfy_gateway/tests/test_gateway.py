from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from workers.comfy_gateway.app import COMFY_GATEWAY_API, create_app, load_config


def _minimal_glb() -> bytes:
    document = b'{"asset":{"version":"2.0"}}'
    document += b" " * ((4 - len(document) % 4) % 4)
    body = struct.pack("<II", len(document), 0x4E4F534A) + document
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _write_config(
    tmp_path: Path,
    *,
    bindings: list[tuple[str, str, str]] | None = None,
    max_result_mb: int = 8,
) -> Path:
    workflow = {
        "1": {"class_type": "Load3D", "inputs": {"mesh": "placeholder.glb"}},
        "2": {"class_type": "TextEncode", "inputs": {"text": "placeholder"}},
        "3": {"class_type": "Seed", "inputs": {"seed": 0}},
        "4": {"class_type": "SaveGLB", "inputs": {"mesh": ["1", 0]}},
    }
    workflow_path = tmp_path / "workflow_api.json"
    raw_workflow = json.dumps(workflow, sort_keys=True).encode("utf-8")
    workflow_path.write_bytes(raw_workflow)
    binding_rows = bindings or [
        ("source_mesh_filename", "1", "mesh"),
        ("prompt", "2", "text"),
        ("seed", "3", "seed"),
    ]
    binding_toml = "\n".join(
        "\n[[workflow.bindings]]\n"
        f'source = "{source}"\nnode_id = "{node_id}"\ninput_name = "{input_name}"'
        for source, node_id, input_name in binding_rows
    )
    config_path = tmp_path / "gateway.toml"
    config_path.write_text(
        "\n".join(
            [
                "[server]",
                'host = "127.0.0.1"',
                "port = 8190",
                f'data_dir = "{(tmp_path / "data").as_posix()}"',
                "max_upload_mb = 8",
                "max_condition_mb = 1",
                f"max_result_mb = {max_result_mb}",
                "",
                "[comfy]",
                'base_url = "http://127.0.0.1:8188"',
                f'input_dir = "{(tmp_path / "comfy-input").as_posix()}"',
                "request_timeout_seconds = 5",
                "",
                "[workflow]",
                'manifest = "comfy-detail-workflow/v1; build=test"',
                f'template_path = "{workflow_path.as_posix()}"',
                f'template_sha256 = "{hashlib.sha256(raw_workflow).hexdigest()}"',
                'output_node_id = "4"',
                'output_key = "mesh"',
                'adherence_mode = "direct_mesh"',
                'model_version = "test-worker-build"',
                "require_source_mesh_binding = true",
                binding_toml,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return config_path


def _form(prompt: str = "add stone trim", *, seed: int = 42) -> tuple[dict[str, str], dict[str, tuple[str, bytes, str]]]:
    invocation = {
        "job_id": "local-job-123",
        "prompt": prompt,
        "seed": seed,
        "quality_profile": "draft",
        "provider_options": {},
    }
    return (
        {
            "invocation": json.dumps(invocation),
            "workflow_manifest": "comfy-detail-workflow/v1; build=test",
        },
        {
            "source_mesh": ("source.glb", _minimal_glb(), "model/gltf-binary"),
            "condition_manifest": (
                "conditions.json",
                json.dumps({"condition_api": "mesh-conditions/v1", "camera": "front"}).encode(),
                "application/json",
            ),
        },
    )


async def _request(app, method: str, path: str, **kwargs: Any) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://gateway.test"
    ) as client:
        return await client.request(method, path, **kwargs)


def test_gateway_submits_idempotently_polls_history_and_returns_bounded_glb(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path))
    raw_calls: list[tuple[str, str]] = []
    queued_workflows: list[dict[str, Any]] = []
    history_calls = 0

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal history_calls
        raw_calls.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/prompt":
            queued_workflows.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "prompt-1"}, request=request)
        if request.method == "GET" and request.url.path == "/history/prompt-1":
            history_calls += 1
            if history_calls == 1:
                return httpx.Response(200, json={}, request=request)
            return httpx.Response(
                200,
                json={
                    "prompt-1": {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {
                            "4": {
                                "mesh": [
                                    {"filename": "result.glb", "subfolder": "meshdetail/test", "type": "output"}
                                ]
                            }
                        },
                    }
                },
                request=request,
            )
        if request.method == "GET" and request.url.path == "/queue":
            return httpx.Response(
                200, json={"queue_running": [[1, "prompt-1"]], "queue_pending": []}, request=request
            )
        if request.method == "GET" and request.url.path == "/view":
            return httpx.Response(200, content=_minimal_glb(), request=request)
        raise AssertionError(f"Unexpected raw ComfyUI request: {request.method} {request.url}")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    headers = {"Idempotency-Key": "local-job-123", "X-Meshdetail-Provider-API": "detail-provider/v1"}
    submitted = asyncio.run(_request(app, "POST", "/v1/jobs", data=data, files=files, headers=headers))

    assert submitted.status_code == 200
    submitted_payload = submitted.json()
    assert submitted_payload["gateway_api"] == COMFY_GATEWAY_API
    assert submitted_payload["status"] == "queued"
    gateway_job_id = submitted_payload["job_id"]
    assert len(queued_workflows) == 1
    assert queued_workflows[0]["1"]["inputs"]["mesh"] == f"meshdetail/{gateway_job_id}/source.glb"
    assert queued_workflows[0]["2"]["inputs"]["text"] == "add stone trim"
    assert queued_workflows[0]["3"]["inputs"]["seed"] == 42
    staged = config.comfy_input_dir / "meshdetail" / gateway_job_id / "source.glb"
    assert staged.read_bytes() == _minimal_glb()

    duplicate_data, duplicate_files = _form()
    duplicate = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=duplicate_data, files=duplicate_files, headers=headers)
    )
    assert duplicate.status_code == 200
    assert duplicate.json()["job_id"] == gateway_job_id
    assert len(queued_workflows) == 1

    running = asyncio.run(_request(app, "GET", f"/v1/jobs/{gateway_job_id}"))
    assert running.status_code == 200
    assert running.json()["status"] == "running"

    complete = asyncio.run(_request(app, "GET", f"/v1/jobs/{gateway_job_id}"))
    assert complete.status_code == 200
    payload = complete.json()
    assert payload["status"] == "succeeded"
    assert base64.b64decode(payload["result"]["mesh_glb_base64"], validate=True) == _minimal_glb()
    assert payload["result"]["metadata"]["workflow_manifest"] == "comfy-detail-workflow/v1; build=test"
    assert ("POST", "/prompt") in raw_calls
    assert ("GET", "/history/prompt-1") in raw_calls
    assert ("GET", "/view") in raw_calls


def test_gateway_rejects_reusing_an_idempotency_key_for_different_request(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path))
    prompt_calls = 0

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal prompt_calls
        if request.method == "POST" and request.url.path == "/prompt":
            prompt_calls += 1
            return httpx.Response(200, json={"prompt_id": "prompt-1"}, request=request)
        raise AssertionError(f"Unexpected raw ComfyUI request: {request.method} {request.url}")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    headers = {"Idempotency-Key": "same-key"}
    first_data, first_files = _form("first prompt")
    first = asyncio.run(_request(app, "POST", "/v1/jobs", data=first_data, files=first_files, headers=headers))
    assert first.status_code == 200
    changed_data, changed_files = _form("different prompt")
    changed = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=changed_data, files=changed_files, headers=headers)
    )
    assert changed.status_code == 409
    assert changed.json()["error"]["code"] == "idempotency_key_reused"
    assert prompt_calls == 1


def test_gateway_cancellation_removes_pending_work_and_forwards_interrupt(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path))
    raw_calls: list[tuple[str, str, bytes]] = []

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        raw_calls.append((request.method, request.url.path, request.content))
        if request.method == "POST" and request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "prompt-cancel"}, request=request)
        if request.method == "POST" and request.url.path in {"/queue", "/interrupt"}:
            return httpx.Response(200, json={"ok": True}, request=request)
        raise AssertionError(f"Unexpected raw ComfyUI request: {request.method} {request.url}")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    submitted = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=data, files=files, headers={"Idempotency-Key": "cancel-key"})
    )
    gateway_job_id = submitted.json()["job_id"]
    cancelled = asyncio.run(
        _request(app, "POST", f"/v1/jobs/{gateway_job_id}/cancel", json={"reason": "user_cancelled"})
    )
    assert cancelled.status_code == 200
    payload = cancelled.json()
    assert payload["accepted"] is True
    assert payload["cancel_forwarded"] is True
    assert payload["status"] == "cancelled"
    assert ("POST", "/queue", b'{"delete":["prompt-cancel"]}') in raw_calls
    assert ("POST", "/interrupt", b"{}") in raw_calls


def test_gateway_refuses_an_unconditioned_workflow_before_contacting_comfyui(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path, bindings=[("prompt", "2", "text")]))
    contacted = False

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal contacted
        contacted = True
        return httpx.Response(500, request=request)

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    response = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=data, files=files, headers={"Idempotency-Key": "unconditioned"})
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "workflow_not_mesh_conditioned"
    assert contacted is False


def test_gateway_marks_an_oversized_comfy_output_failed_without_returning_it(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path, max_result_mb=1))

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "prompt-big"}, request=request)
        if request.method == "GET" and request.url.path == "/history/prompt-big":
            return httpx.Response(
                200,
                json={
                    "prompt-big": {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {"4": {"mesh": [{"filename": "huge.glb", "subfolder": "", "type": "output"}]}},
                    }
                },
                request=request,
            )
        if request.method == "GET" and request.url.path == "/view":
            return httpx.Response(
                200,
                content=_minimal_glb(),
                headers={"content-length": str(2 * 1024 * 1024)},
                request=request,
            )
        raise AssertionError(f"Unexpected raw ComfyUI request: {request.method} {request.url}")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    submitted = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=data, files=files, headers={"Idempotency-Key": "large-output"})
    )
    status = asyncio.run(_request(app, "GET", f"/v1/jobs/{submitted.json()['job_id']}"))
    assert status.status_code == 200
    assert status.json()["status"] == "failed"
    assert status.json()["error"]["code"] == "comfy_output_too_large"


def test_gateway_releases_gpu_memory_when_no_job_is_active(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path))
    free_bodies: list[bytes] = []

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/free":
            free_bodies.append(request.content)
            return httpx.Response(200, json={}, request=request)
        raise AssertionError(f"Unexpected raw ComfyUI request: {request.method} {request.url}")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    response = asyncio.run(_request(app, "POST", "/v1/maintenance/release-gpu"))

    assert response.status_code == 200
    assert response.json() == {"gateway_api": COMFY_GATEWAY_API, "released": True}
    assert len(free_bodies) == 1
    assert json.loads(free_bodies[0]) == {"unload_models": True, "free_memory": True}


def test_gateway_refuses_gpu_release_while_a_job_is_queued_or_running(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path))
    free_calls = 0

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        nonlocal free_calls
        if request.method == "POST" and request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "prompt-busy"}, request=request)
        if request.method == "POST" and request.url.path == "/free":
            free_calls += 1
            return httpx.Response(200, json={}, request=request)
        raise AssertionError(f"Unexpected raw ComfyUI request: {request.method} {request.url}")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    submitted = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=data, files=files, headers={"Idempotency-Key": "gpu-busy"})
    )
    assert submitted.status_code == 200
    assert submitted.json()["status"] == "queued"

    refused = asyncio.run(_request(app, "POST", "/v1/maintenance/release-gpu"))

    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "gpu_busy"
    assert free_calls == 0


def test_gateway_reports_unreachable_comfyui_during_gpu_release(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path))

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    response = asyncio.run(_request(app, "POST", "/v1/maintenance/release-gpu"))

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "comfy_unavailable"


_FAKE_PNG = b"\x89PNG\r\n\x1a\n" + b"gateway-test-png"


def _glb_with_positions(positions: list[tuple[float, float, float]]) -> bytes:
    binary = b"".join(struct.pack("<fff", *position) for position in positions)
    mins = [min(p[i] for p in positions) for i in range(3)]
    maxs = [max(p[i] for p in positions) for i in range(3)]
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(binary)}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC3",
                "min": mins,
                "max": maxs,
            }
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    document = json.dumps(gltf, separators=(",", ":")).encode()
    document += b" " * ((4 - len(document) % 4) % 4)
    body = struct.pack("<II", len(document), 0x4E4F534A) + document
    body += struct.pack("<II", len(binary), 0x004E4942) + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _decode_positions(glb: bytes) -> tuple[list[tuple[float, float, float]], list[float], list[float]]:
    offset = 12
    chunks: dict[bytes, bytes] = {}
    while offset < len(glb):
        length, kind = struct.unpack_from("<I4s", glb, offset)
        chunks[kind] = glb[offset + 8 : offset + 8 + length]
        offset += 8 + length
    gltf = json.loads(chunks[b"JSON"])
    accessor = gltf["accessors"][0]
    binary = chunks[b"BIN\x00"]
    positions = [
        struct.unpack_from("<fff", binary, index * 12) for index in range(accessor["count"])
    ]
    return positions, accessor["min"], accessor["max"]


def _write_conditioned_config(
    tmp_path: Path,
    *,
    conditioner_toml: str = "",
    output_scale: float | None = None,
    image_views: tuple[str, ...] = ("front", "right"),
) -> Path:
    workflow = {
        "5": {"class_type": "LoadImage", "inputs": {"image": "placeholder-front.png"}},
        "6": {"class_type": "LoadImage", "inputs": {"image": "placeholder-right.png"}},
        "3": {"class_type": "Seed", "inputs": {"seed": 0}},
        "4": {"class_type": "SaveGLB", "inputs": {"mesh": ["5", 0]}},
    }
    workflow_path = tmp_path / "workflow_api.json"
    raw_workflow = json.dumps(workflow, sort_keys=True).encode("utf-8")
    workflow_path.write_bytes(raw_workflow)
    view_nodes = {"front": "5", "right": "6"}
    binding_toml = "\n".join(
        "\n[[workflow.bindings]]\n"
        f'source = "condition_image.{view}"\nnode_id = "{view_nodes[view]}"\ninput_name = "image"'
        for view in image_views
    )
    binding_toml += '\n\n[[workflow.bindings]]\nsource = "seed"\nnode_id = "3"\ninput_name = "seed"'
    scale_line = f"output_scale = {output_scale}" if output_scale is not None else ""
    config_path = tmp_path / "gateway.toml"
    config_path.write_text(
        "\n".join(
            [
                "[server]",
                'host = "127.0.0.1"',
                "port = 8190",
                f'data_dir = "{(tmp_path / "data").as_posix()}"',
                "max_upload_mb = 8",
                "max_condition_mb = 1",
                "max_result_mb = 8",
                "",
                "[comfy]",
                'base_url = "http://127.0.0.1:8188"',
                f'input_dir = "{(tmp_path / "comfy-input").as_posix()}"',
                "request_timeout_seconds = 5",
                "",
                "[workflow]",
                'manifest = "comfy-detail-workflow/v1; build=test"',
                f'template_path = "{workflow_path.as_posix()}"',
                f'template_sha256 = "{hashlib.sha256(raw_workflow).hexdigest()}"',
                'output_node_id = "4"',
                'output_key = "mesh"',
                'adherence_mode = "render_conditioned"',
                'model_version = "test-worker-build"',
                "require_source_mesh_binding = true",
                scale_line,
                binding_toml,
                "",
                conditioner_toml,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return config_path


def _stub_conditioner_toml(tmp_path: Path) -> str:
    stub_path = tmp_path / "stub_conditioner.py"
    stub_path.write_text(
        "\n".join(
            [
                "import argparse, hashlib, json",
                "from pathlib import Path",
                "parser = argparse.ArgumentParser()",
                "parser.add_argument('--source'); parser.add_argument('--output')",
                "parser.add_argument('--resolution', type=int)",
                "args = parser.parse_args()",
                "out = Path(args.output); out.mkdir(parents=True, exist_ok=True)",
                "src = Path(args.source).read_bytes()",
                "views = ['front', 'rear', 'left', 'right', 'top', 'bottom']",
                "entries = []",
                "for view in views:",
                "    data = b'\\x89PNG\\r\\n\\x1a\\n' + view.encode()",
                "    (out / (view + '.png')).write_bytes(data)",
                "    entries.append({'name': view, 'filename': view + '.png',",
                "        'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data),",
                "        'camera_position': [0.0, -2.0, 0.0], 'camera_target': [0.0, 0.0, 0.0],",
                "        'view_direction': [0.0, 1.0, 0.0]})",
                "manifest = {",
                "    'schema': 'ai-detail-pipeline/condition-manifest/v1',",
                "    'conditioner': {'id': 'blender-multiview-conditioner', 'version': 'stub', 'blender_version': 'stub'},",
                "    'source': {'filename': Path(args.source).name, 'sha256': hashlib.sha256(src).hexdigest(), 'bytes': len(src)},",
                "    'coordinate_frame': {'working_up_axis': '+Z', 'handedness': 'right_handed', 'description': 'stub frame'},",
                "    'framing': {'projection': 'orthographic', 'center': [0.0, 0.0, 0.0], 'largest_extent': 1.0,",
                "        'ortho_scale': 1.25, 'margin': 1.25,",
                "        'axis_aligned_bounds': {'minimum': [-0.5, -0.5, -0.5], 'maximum': [0.5, 0.5, 0.5]}},",
                "    'render': {'engine': 'BLENDER_EEVEE', 'resolution': [args.resolution, args.resolution]},",
                "    'views': entries,",
                "}",
                "(out / 'condition-manifest.json').write_text(json.dumps(manifest))",
            ]
        ),
        encoding="utf-8",
    )
    return "\n".join(
        [
            "[conditioner]",
            'kind = "external_command"',
            "command = ["
            + ", ".join(
                f'"{part}"'
                for part in (
                    Path(sys.executable).as_posix(),
                    stub_path.as_posix(),
                    "--source",
                    "{source}",
                    "--output",
                    "{output}",
                    "--resolution",
                    "{resolution}",
                )
            )
            + "]",
            "resolution = 128",
            "timeout_seconds = 60",
        ]
    )


def _poll_until_terminal(app, job_id: str, *, attempts: int = 100) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for _ in range(attempts):
        response = asyncio.run(_request(app, "GET", f"/v1/jobs/{job_id}"))
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] in {"succeeded", "failed", "cancelled"}:
            return payload
        time.sleep(0.1)
    raise AssertionError(f"gateway job did not reach a terminal state: {payload}")


def test_gateway_binds_client_supplied_condition_images_inline(tmp_path: Path) -> None:
    config = load_config(_write_conditioned_config(tmp_path))
    queued_workflows: list[dict[str, Any]] = []

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/prompt":
            queued_workflows.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "prompt-images"}, request=request)
        raise AssertionError(f"Unexpected raw ComfyUI request: {request.method} {request.url}")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    upload_files = [
        ("source_mesh", files["source_mesh"]),
        ("condition_manifest", files["condition_manifest"]),
        ("condition_images", ("front.png", _FAKE_PNG, "image/png")),
        ("condition_images", ("right.png", _FAKE_PNG + b"right", "image/png")),
    ]
    submitted = asyncio.run(
        _request(
            app, "POST", "/v1/jobs", data=data, files=upload_files, headers={"Idempotency-Key": "client-images"}
        )
    )
    assert submitted.status_code == 200
    job_id = submitted.json()["job_id"]
    assert len(queued_workflows) == 1
    assert queued_workflows[0]["5"]["inputs"]["image"] == f"meshdetail/{job_id}/condition-front.png"
    assert queued_workflows[0]["6"]["inputs"]["image"] == f"meshdetail/{job_id}/condition-right.png"
    staged_front = config.comfy_input_dir / "meshdetail" / job_id / "condition-front.png"
    assert staged_front.read_bytes() == _FAKE_PNG


def test_gateway_rejects_incomplete_client_condition_views(tmp_path: Path) -> None:
    config = load_config(_write_conditioned_config(tmp_path))

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("ComfyUI must not be contacted for an invalid upload")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    upload_files = [
        ("source_mesh", files["source_mesh"]),
        ("condition_manifest", files["condition_manifest"]),
        ("condition_images", ("front.png", _FAKE_PNG, "image/png")),
    ]
    response = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=data, files=upload_files, headers={"Idempotency-Key": "missing-view"})
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_condition_image"


def test_gateway_requires_conditioning_when_no_images_and_no_conditioner(tmp_path: Path) -> None:
    config = load_config(_write_conditioned_config(tmp_path))

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("ComfyUI must not be contacted without conditioning inputs")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    response = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=data, files=files, headers={"Idempotency-Key": "no-conditioning"})
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "conditioning_required"


def test_gateway_runs_stub_conditioner_then_enqueues_and_succeeds(tmp_path: Path) -> None:
    config = load_config(
        _write_conditioned_config(tmp_path, conditioner_toml=_stub_conditioner_toml(tmp_path))
    )
    queued_workflows: list[dict[str, Any]] = []

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/prompt":
            queued_workflows.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "prompt-conditioned"}, request=request)
        if request.method == "GET" and request.url.path == "/history/prompt-conditioned":
            return httpx.Response(
                200,
                json={
                    "prompt-conditioned": {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {"4": {"mesh": [{"filename": "result.glb", "subfolder": "", "type": "output"}]}},
                    }
                },
                request=request,
            )
        if request.method == "GET" and request.url.path == "/view":
            return httpx.Response(200, content=_minimal_glb(), request=request)
        if request.method == "GET" and request.url.path == "/queue":
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []}, request=request)
        raise AssertionError(f"Unexpected raw ComfyUI request: {request.method} {request.url}")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    submitted = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=data, files=files, headers={"Idempotency-Key": "stub-conditioner"})
    )
    assert submitted.status_code == 200
    assert submitted.json()["status"] == "queued"
    job_id = submitted.json()["job_id"]
    payload = _poll_until_terminal(app, job_id)
    assert payload["status"] == "succeeded"
    assert payload["result"]["adherence_mode"] == "render_conditioned"
    assert payload["result"]["metadata"]["condition_views"] == ["front", "right"]
    assert len(queued_workflows) == 1
    assert queued_workflows[0]["5"]["inputs"]["image"] == f"meshdetail/{job_id}/condition-front.png"
    staged = config.comfy_input_dir / "meshdetail" / job_id / "condition-right.png"
    assert staged.is_file()


def test_gateway_cancels_a_job_during_conditioning_without_contacting_comfyui(tmp_path: Path) -> None:
    sleeper = "\n".join(
        [
            "[conditioner]",
            'kind = "external_command"',
            f'command = ["{Path(sys.executable).as_posix()}", "-c", "import time; time.sleep(120)"]',
            "resolution = 128",
            "timeout_seconds = 180",
        ]
    )
    config = load_config(_write_conditioned_config(tmp_path, conditioner_toml=sleeper))

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("ComfyUI must not be contacted for a job cancelled during conditioning")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    submitted = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=data, files=files, headers={"Idempotency-Key": "cancel-conditioning"})
    )
    assert submitted.json()["status"] == "queued"
    job_id = submitted.json()["job_id"]
    time.sleep(0.3)
    cancelled = asyncio.run(
        _request(app, "POST", f"/v1/jobs/{job_id}/cancel", json={"reason": "operator stop"})
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    final = asyncio.run(_request(app, "GET", f"/v1/jobs/{job_id}"))
    assert final.json()["status"] == "cancelled"


def test_gateway_scales_output_positions_into_the_unit_box(tmp_path: Path) -> None:
    config = load_config(_write_conditioned_config(tmp_path, output_scale=0.5))
    raw_output = _glb_with_positions([(1.0, 1.0, 1.0), (-1.0, -0.5, 0.25), (0.0, 0.96, -1.0)])

    def comfy_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "prompt-scaled"}, request=request)
        if request.method == "GET" and request.url.path == "/history/prompt-scaled":
            return httpx.Response(
                200,
                json={
                    "prompt-scaled": {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {"4": {"mesh": [{"filename": "result.glb", "subfolder": "", "type": "output"}]}},
                    }
                },
                request=request,
            )
        if request.method == "GET" and request.url.path == "/view":
            return httpx.Response(200, content=raw_output, request=request)
        raise AssertionError(f"Unexpected raw ComfyUI request: {request.method} {request.url}")

    app = create_app(config, comfy_transport=httpx.MockTransport(comfy_handler))
    data, files = _form()
    upload_files = [
        ("source_mesh", files["source_mesh"]),
        ("condition_manifest", files["condition_manifest"]),
        ("condition_images", ("front.png", _FAKE_PNG, "image/png")),
        ("condition_images", ("right.png", _FAKE_PNG, "image/png")),
    ]
    submitted = asyncio.run(
        _request(app, "POST", "/v1/jobs", data=data, files=upload_files, headers={"Idempotency-Key": "scaled"})
    )
    payload = _poll_until_terminal(app, submitted.json()["job_id"])
    assert payload["status"] == "succeeded"
    assert payload["result"]["metadata"]["output_scale"] == 0.5
    scaled = base64.b64decode(payload["result"]["mesh_glb_base64"], validate=True)
    positions, minimum, maximum = _decode_positions(scaled)
    assert positions[0] == (0.5, 0.5, 0.5)
    assert positions[1] == (-0.5, -0.25, 0.125)
    assert minimum == [-0.5, -0.25, -0.5]
    assert maximum == [0.5, 0.5, 0.5]
    magic, version, declared = struct.unpack_from("<4sII", scaled, 0)
    assert magic == b"glTF" and declared == len(scaled)
