from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from time import sleep

from fastapi.testclient import TestClient

from ai_detail_pipeline.api import create_app
from ai_detail_pipeline.config import default_config
from ai_detail_pipeline.contracts import (
    PipelineDefinition,
    ProviderCapabilities,
    ProviderExecution,
    ProviderManifest,
)
from ai_detail_pipeline.errors import PipelineError

from .helpers import minimal_png, minimal_triangle_glb


def _wait_for_terminal_job(client: TestClient, job_id: str) -> dict:
    for _ in range(100):
        response = client.get(f"/v1/detail-jobs/{job_id}")
        assert response.status_code == 200
        payload = response.json()
        if payload["status"] in {"succeeded", "failed", "cancelled"}:
            return payload
        sleep(0.01)
    raise AssertionError("job did not reach a terminal state")


def test_passthrough_end_to_end_and_cache(tmp_path) -> None:
    source = minimal_triangle_glb()
    app = create_app(default_config(tmp_path / "data"))
    with TestClient(app) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={"glb": ("selection.glb", source, "model/gltf-binary")},
        )
        assert upload.status_code == 201, upload.text
        asset_id = upload.json()["asset"]["id"]

        created = client.post(
            "/v1/detail-jobs",
            json={"asset_id": asset_id, "prompt": "ornate sci-fi doorway", "seed": 42},
        )
        assert created.status_code == 202, created.text
        completed = _wait_for_terminal_job(client, created.json()["id"])
        assert completed["status"] == "succeeded", completed
        assert completed["result"]["provider"]["adherence_mode"] == "direct_mesh"
        assert completed["result"]["source_mesh"]["id"] == asset_id

        visual_id = completed["result"]["visual_mesh"]["id"]
        artifact = client.get(f"/v1/artifacts/{visual_id}")
        assert artifact.status_code == 200
        assert artifact.content == source

        events = client.get(f"/v1/detail-jobs/{completed['id']}/events")
        assert events.status_code == 200
        assert [event["kind"] for event in events.json()] == [
            "job_created",
            "job_started",
            "job_succeeded",
        ]

        cached = client.post(
            "/v1/detail-jobs",
            json={"asset_id": asset_id, "prompt": "ornate sci-fi doorway", "seed": 42},
        )
        assert cached.status_code == 202
        cached_payload = cached.json()
        assert cached_payload["status"] == "succeeded"
        assert cached_payload["cached_from"] == completed["id"]


def _condition_capable_config(tmp_path):
    base = default_config(tmp_path / "data")
    provider = ProviderManifest(
        id="passthrough-views",
        adapter="passthrough",
        version="test",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt", "condition_images"],
            outputs=["mesh_glb"],
            adherence_modes=["direct_mesh"],
        ),
        execution=ProviderExecution(kind="in_process", devices=["cpu"]),
    )
    return replace(
        base,
        providers={provider.id: provider},
        pipelines={
            "default": PipelineDefinition(id="default", version="test", provider_id=provider.id)
        },
    )


def _upload_condition_png(client: TestClient, content: bytes, filename: str = "view-front.png") -> str:
    response = client.post(
        "/v1/assets/condition-image",
        files={"png": (filename, content, "image/png")},
    )
    assert response.status_code == 201, response.text
    return response.json()["asset"]["id"]


def test_condition_image_upload_stores_content_addressed_png(tmp_path) -> None:
    content = minimal_png(b"front-render")
    with TestClient(create_app(default_config(tmp_path / "data"))) as client:
        response = client.post(
            "/v1/assets/condition-image",
            files={"png": ("view-front.png", content, "image/png")},
        )
        assert response.status_code == 201, response.text
        asset = response.json()["asset"]
        assert asset["id"] == sha256(content).hexdigest()
        assert asset["media_type"] == "image/png"

        stored = client.get(f"/v1/artifacts/{asset['id']}")
        assert stored.status_code == 200
        assert stored.content == content


def test_condition_image_upload_rejects_non_png(tmp_path) -> None:
    with TestClient(create_app(default_config(tmp_path / "data"))) as client:
        response = client.post(
            "/v1/assets/condition-image",
            files={"png": ("view-front.png", b"not-a-png", "image/png")},
        )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_condition_png"


def test_detail_job_with_condition_images_and_image_sensitive_cache(tmp_path) -> None:
    with TestClient(create_app(_condition_capable_config(tmp_path))) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={"glb": ("selection.glb", minimal_triangle_glb(), "model/gltf-binary")},
        )
        assert upload.status_code == 201, upload.text
        asset_id = upload.json()["asset"]["id"]
        front_id = _upload_condition_png(client, minimal_png(b"front-a"), "view-front.png")
        right_id = _upload_condition_png(client, minimal_png(b"right-a"), "view-right.png")
        other_front_id = _upload_condition_png(client, minimal_png(b"front-b"), "view-front.png")

        request = {
            "asset_id": asset_id,
            "prompt": "ornate sci-fi doorway",
            "seed": 42,
            "condition_images": {"front": front_id, "right": right_id},
        }
        created = client.post("/v1/detail-jobs", json=request)
        assert created.status_code == 202, created.text
        completed = _wait_for_terminal_job(client, created.json()["id"])
        assert completed["status"] == "succeeded", completed
        assert completed["request"]["condition_images"] == {"front": front_id, "right": right_id}

        # The identical image set is a cache hit; any different set is not.
        repeated = client.post("/v1/detail-jobs", json=request)
        assert repeated.status_code == 202
        assert repeated.json()["cached_from"] == completed["id"]

        different_render = client.post(
            "/v1/detail-jobs",
            json={**request, "condition_images": {"front": other_front_id, "right": right_id}},
        )
        assert different_render.status_code == 202
        assert different_render.json()["cached_from"] is None

        fewer_views = client.post(
            "/v1/detail-jobs",
            json={**request, "condition_images": {"front": front_id}},
        )
        assert fewer_views.status_code == 202
        assert fewer_views.json()["cached_from"] is None


def test_detail_job_rejects_unknown_condition_view_name(tmp_path) -> None:
    with TestClient(create_app(_condition_capable_config(tmp_path))) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={"glb": ("selection.glb", minimal_triangle_glb(), "model/gltf-binary")},
        )
        assert upload.status_code == 201, upload.text
        front_id = _upload_condition_png(client, minimal_png(b"front-a"))
        created = client.post(
            "/v1/detail-jobs",
            json={
                "asset_id": upload.json()["asset"]["id"],
                "prompt": "ornate sci-fi doorway",
                "seed": 42,
                "condition_images": {"diagonal": front_id},
            },
        )
    assert created.status_code == 422
    assert "canonical views" in created.text


def test_detail_job_rejects_missing_or_non_png_condition_artifacts(tmp_path) -> None:
    with TestClient(create_app(_condition_capable_config(tmp_path))) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={"glb": ("selection.glb", minimal_triangle_glb(), "model/gltf-binary")},
        )
        assert upload.status_code == 201, upload.text
        asset_id = upload.json()["asset"]["id"]

        missing = client.post(
            "/v1/detail-jobs",
            json={
                "asset_id": asset_id,
                "prompt": "ornate sci-fi doorway",
                "seed": 42,
                "condition_images": {"front": "a" * 64},
            },
        )
        assert missing.status_code == 422, missing.text
        assert missing.json()["detail"]["code"] == "unknown_condition_image"

        # A stored artifact of the wrong media type (the mesh itself) is equally invalid.
        not_png = client.post(
            "/v1/detail-jobs",
            json={
                "asset_id": asset_id,
                "prompt": "ornate sci-fi doorway",
                "seed": 42,
                "condition_images": {"front": asset_id},
            },
        )
        assert not_png.status_code == 422, not_png.text
        assert not_png.json()["detail"]["code"] == "unknown_condition_image"


def test_detail_job_rejects_condition_images_for_provider_without_capability(tmp_path) -> None:
    with TestClient(create_app(default_config(tmp_path / "data"))) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={"glb": ("selection.glb", minimal_triangle_glb(), "model/gltf-binary")},
        )
        assert upload.status_code == 201, upload.text
        front_id = _upload_condition_png(client, minimal_png(b"front-a"))
        created = client.post(
            "/v1/detail-jobs",
            json={
                "asset_id": upload.json()["asset"]["id"],
                "prompt": "ornate sci-fi doorway",
                "seed": 42,
                "condition_images": {"front": front_id},
            },
        )
    assert created.status_code == 422, created.text
    payload = created.json()["detail"]
    assert payload["code"] == "provider_capability_mismatch"
    assert "condition images" in payload["message"]


def test_upload_rejects_non_glb(tmp_path) -> None:
    with TestClient(create_app(default_config(tmp_path / "data"))) as client:
        response = client.post(
            "/v1/assets/mesh",
            files={"glb": ("not-a-mesh.bin", b"not-a-glb", "application/octet-stream")},
        )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_source_glb"


def test_triangle_budget_is_enforced(tmp_path) -> None:
    app = create_app(default_config(tmp_path / "data"))
    with TestClient(app) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={"glb": ("two-triangles.glb", minimal_triangle_glb(position_count=6), "model/gltf-binary")},
        )
        assert upload.status_code == 201, upload.text
        created = client.post(
            "/v1/detail-jobs",
            json={
                "asset_id": upload.json()["asset"]["id"],
                "prompt": "small industrial seam",
                "seed": 42,
                "constraints": {"max_triangles": 1},
            },
        )
        assert created.status_code == 202, created.text
        completed = _wait_for_terminal_job(client, created.json()["id"])

    assert completed["status"] == "failed"
    assert completed["error"]["code"] == "output_triangle_budget_exceeded"


def test_output_with_node_transform_is_rejected_before_envelope_acceptance(tmp_path) -> None:
    app = create_app(default_config(tmp_path / "data"))
    with TestClient(app) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={
                "glb": (
                    "translated.glb",
                    minimal_triangle_glb(node_translation=(100.0, 0.0, 0.0)),
                    "model/gltf-binary",
                )
            },
        )
        assert upload.status_code == 201, upload.text
        created = client.post(
            "/v1/detail-jobs",
            json={"asset_id": upload.json()["asset"]["id"], "prompt": "small industrial seam", "seed": 42},
        )
        assert created.status_code == 202, created.text
        completed = _wait_for_terminal_job(client, created.json()["id"])

    assert completed["status"] == "failed"
    assert completed["error"]["code"] == "output_has_unbaked_node_transforms"


def test_provider_must_advertise_a_mesh_glb_output(tmp_path) -> None:
    base = default_config(tmp_path / "data")
    non_mesh_provider = ProviderManifest(
        id="texture-only",
        adapter="passthrough",
        version="test",
        capabilities=ProviderCapabilities(
            inputs=["mesh_glb", "prompt"],
            outputs=["pbr_materials"],
            adherence_modes=["direct_mesh"],
        ),
        execution=ProviderExecution(kind="in_process", devices=["cpu"]),
    )
    config = replace(
        base,
        providers={non_mesh_provider.id: non_mesh_provider},
        pipelines={
            "default": PipelineDefinition(
                id="default", version="test", provider_id=non_mesh_provider.id
            )
        },
    )
    with TestClient(create_app(config)) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={"glb": ("selection.glb", minimal_triangle_glb(), "model/gltf-binary")},
        )
        assert upload.status_code == 201, upload.text
        created = client.post(
            "/v1/detail-jobs",
            json={"asset_id": upload.json()["asset"]["id"], "prompt": "industrial seam", "seed": 42},
        )
        assert created.status_code == 202, created.text
        completed = _wait_for_terminal_job(client, created.json()["id"])

    assert completed["status"] == "failed"
    assert completed["error"]["code"] == "provider_capability_mismatch"


def test_provider_reported_cancellation_becomes_a_cancelled_local_job(monkeypatch, tmp_path) -> None:
    app = create_app(default_config(tmp_path / "data"))

    async def cancelled_provider(*_args, **_kwargs):
        raise PipelineError("provider_cancelled", "Gateway cancelled the external job.")

    monkeypatch.setattr(app.state.detail_service.engine, "execute", cancelled_provider)
    with TestClient(app) as client:
        upload = client.post(
            "/v1/assets/mesh",
            files={"glb": ("selection.glb", minimal_triangle_glb(), "model/gltf-binary")},
        )
        assert upload.status_code == 201, upload.text
        created = client.post(
            "/v1/detail-jobs",
            json={"asset_id": upload.json()["asset"]["id"], "prompt": "industrial seam", "seed": 42},
        )
        assert created.status_code == 202, created.text
        completed = _wait_for_terminal_job(client, created.json()["id"])

    assert completed["status"] == "cancelled"
    assert completed["error"] is None
