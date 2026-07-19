"""Opt-in remote adapter for the Tripo3D cloud multiview-to-model API.

Only the client-rendered condition view PNGs ever leave the machine. The source
mesh, the prompt, and the condition manifest are intentionally NOT transmitted:
Tripo's v3 ``multiview_to_model`` task type is conditioned purely on ordered
view images, and the adapter keeps egress minimal by design.

Verified API contract (probed live 2026-07-19 against the production service
with a real key; the account balance was 0, so every schema-valid request
terminated at the free "insufficient credit" gate and nothing billable was
ever created):

* Auth: ``Authorization: Bearer <key>`` on every api/openapi request.
* v2 base ``https://api.tripo3d.ai/v2/openapi``:
  - ``GET  /user/balance``     -> ``{"code":0,"data":{"balance":0,"frozen":0}}``
  - ``POST /upload/sts``       multipart field ``file`` (tested with a tiny
    PNG) -> ``{"code":0,"data":{"image_token":"<uuid>"}}``.  This is the only
    upload endpoint; every probed v3 upload path (``/v3/upload``,
    ``/v3/upload/sts``, ``/v3/openapi/upload/sts``) returned 404 code 4001.
* v3 base ``https://openapi.tripo3d.ai/v3``:
  - ``POST /generation/multiview-to-model`` JSON body.  Validation messages
    observed (HTTP 400, ``code`` 1004):
      * empty body           -> "model is required, allowed values: P1-20260311,
                                v2.5-20250123, v3.0-20250812, v3.1-20260211"
      * model only           -> "files or inputs are required for multiview_to_model"
      * files=[{...}] (n!=4) -> "files with exactly 4 items are required ..."
      * files=[{},{},{},{}]  -> "first file (front view) is required"
      * front only           -> "at least 2 multiview files must be provided"
    So ``files`` is an ordered 4-slot array [front, left, back, right] exactly
    like Tripo v2; empty ``{}`` objects are valid placeholders for missing
    views.  A body of ``{"model": ..., "files": [{"type":"png","file_token":
    <v2 image_token>}, {}, {}, {"type":"png","file_token": ...}]}`` passed all
    schema validation and returned HTTP 403 ``{"code":2010,"message":"You
    don't have enough credit to create this task"}`` -- confirming that v2
    upload tokens ARE accepted by v3 and that this exact body shape is what a
    funded run will submit.
  - Unknown top-level fields are silently ignored (a bogus field progressed to
    the next validation stage), and wrong-typed ``prompt``/``texture``/``seed``
    values did NOT produce deserialization errors (unlike ``files``), so none
    of those could be confirmed as supported parameters of multiview_to_model.
    The adapter therefore sends ONLY ``model`` and ``files``.
  - ``GET /tasks/{task_id}``: fake id -> 404 ``{"code":2001,"message":"The
    task is not found"}``.  Per the published quickstart the terminal statuses
    are success/failed/cancelled/banned and a successful task carries
    ``output.model_url`` (a GLB whose signed URL expires after ~5 minutes, so
    it is downloaded immediately).
  - No cancel endpoint exists: ``DELETE /tasks/{id}`` -> 405 "use GET" and
    ``POST /tasks/{id}/cancel`` -> 404.  Cancellation is therefore local-only:
    the adapter stops polling and marks the job cancelled.
* Error envelope everywhere: ``{"code": <int>, "status": "error", "message",
  "suggestion", "request_id"}``; ``code`` 0 means success.

Unconfirmed until the first funded live run (balance was 0):
* The success payload of task creation (assumed ``{"code":0,"data":{"task_id":
  ...}}`` per the v2 contract and the quickstart).
* The exact in-progress status strings and the full success ``output`` shape.
* Whether the signed ``model_url`` responds without redirects (assumed direct).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import struct
from time import monotonic, perf_counter
from typing import Any
from urllib.parse import quote

import httpx

from ..contracts import ProviderInvocation
from ..errors import PipelineError, ProviderUnavailable
from .base import DetailProvider, GeneratedMesh, ProviderRunContext


TRIPO_UPLOAD_URL = "https://api.tripo3d.ai/v2/openapi/upload/sts"
TRIPO_V3_BASE_URL = "https://openapi.tripo3d.ai/v3"
TRIPO_ALLOWED_MODELS = (
    "P1-20260311",
    "v2.5-20250123",
    "v3.0-20250812",
    "v3.1-20260211",
)
TRIPO_DEFAULT_MODEL = "v3.1-20260211"
TRIPO_DEFAULT_API_KEY_ENV = "MESHDETAIL_TRIPO_API_KEY"

# Tripo's ordered 4-slot multiview array, mapped from canonical view names.
# "rear" is MeshDetail's canonical name for Tripo's "back" slot; top/bottom
# renders have no Tripo slot and are skipped with a warning.
_VIEW_SLOTS = {"front": 0, "left": 1, "rear": 2, "right": 3}
_TRIPO_SUCCESS_STATUS = "success"
_TRIPO_FAILURE_STATUSES = frozenset({"failed", "banned"})
_TRIPO_CANCELLED_STATUS = "cancelled"
_TRIPO_INSUFFICIENT_CREDIT_CODE = 2010
# Envelope responses are tiny; a fixed bound keeps a misbehaving endpoint from
# streaming an unbounded body into memory.
_MAX_ENVELOPE_BYTES = 1_048_576


def _numeric_setting(
    settings: dict[str, Any], name: str, default: float, *, minimum: float, maximum: float
) -> float:
    raw = settings.get(name, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ProviderUnavailable(f"Tripo setting '{name}' must be a number.")
    value = float(raw)
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ProviderUnavailable(
            f"Tripo setting '{name}' must be between {minimum:g} and {maximum:g}."
        )
    return value


def _safe_message(value: Any, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    return value[:2_000] or fallback


def _scale_glb_positions(data: bytes, scale: float) -> bytes:
    """Uniformly scale every mesh POSITION accessor of a binary GLB.

    Adapted from the comfy-detail-gateway's deterministic output rescaler:
    Tripo's generated geometry is normalized to roughly ``[-1, 1]`` while the
    MeshDetail unit-box contract expects ``[-0.5, 0.5]``.  Only plain float32
    VEC3 POSITION data backed by the GLB BIN chunk is supported; anything else
    fails closed with a ``PipelineError``.
    """

    if len(data) < 20:
        raise PipelineError("tripo_invalid_result_glb", "Tripo output is shorter than a GLB header.")
    magic, version, declared_length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or declared_length != len(data):
        raise PipelineError(
            "tripo_invalid_result_glb", "Tripo output is not a complete glTF 2.0 binary GLB."
        )
    offset = 12
    chunks: list[tuple[bytes, bytearray]] = []
    while offset + 8 <= len(data):
        chunk_length, chunk_type = struct.unpack_from("<I4s", data, offset)
        if offset + 8 + chunk_length > len(data):
            raise PipelineError("tripo_invalid_result_glb", "Tripo output GLB chunk exceeds its container.")
        chunks.append((chunk_type, bytearray(data[offset + 8 : offset + 8 + chunk_length])))
        offset += 8 + chunk_length
    json_index = next((i for i, (kind, _) in enumerate(chunks) if kind == b"JSON"), None)
    bin_index = next((i for i, (kind, _) in enumerate(chunks) if kind == b"BIN\x00"), None)
    if json_index is None or bin_index is None:
        raise PipelineError("tripo_invalid_result_glb", "Tripo output GLB is missing its JSON or BIN chunk.")
    try:
        gltf = json.loads(bytes(chunks[json_index][1]))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PipelineError("tripo_invalid_result_glb", "Tripo output GLB JSON chunk is invalid.") from exc
    binary = chunks[bin_index][1]

    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    position_indices: set[int] = set()
    for mesh in gltf.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            attributes = primitive.get("attributes", {})
            if "POSITION" in attributes:
                position_indices.add(int(attributes["POSITION"]))
    for accessor_index in sorted(position_indices):
        try:
            accessor = accessors[accessor_index]
        except (IndexError, TypeError) as exc:
            raise PipelineError(
                "tripo_invalid_result_glb", "Tripo output references a missing POSITION accessor."
            ) from exc
        if accessor.get("componentType") != 5126 or accessor.get("type") != "VEC3" or "sparse" in accessor:
            raise PipelineError(
                "tripo_invalid_result_glb", "Tripo output POSITION accessor is not plain float32 VEC3 data."
            )
        try:
            view = buffer_views[int(accessor["bufferView"])]
        except (KeyError, IndexError, TypeError) as exc:
            raise PipelineError(
                "tripo_invalid_result_glb", "Tripo output POSITION accessor has no buffer view."
            ) from exc
        if view.get("buffer", 0) != 0:
            raise PipelineError(
                "tripo_invalid_result_glb", "Tripo output POSITION data is outside the GLB BIN chunk."
            )
        stride = int(view.get("byteStride", 12))
        base = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
        count = int(accessor["count"])
        if stride < 12 or base < 0 or count < 0 or base + (count - 1) * stride + 12 > len(binary):
            raise PipelineError(
                "tripo_invalid_result_glb", "Tripo output POSITION accessor exceeds the BIN chunk."
            )
        for element in range(count):
            element_offset = base + element * stride
            x, y, z = struct.unpack_from("<fff", binary, element_offset)
            struct.pack_into("<fff", binary, element_offset, x * scale, y * scale, z * scale)
        for bound in ("min", "max"):
            if isinstance(accessor.get(bound), list):
                accessor[bound] = [float(value) * scale for value in accessor[bound]]

    encoded = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((4 - len(encoded) % 4) % 4)
    chunks[json_index] = (b"JSON", bytearray(encoded))
    total = 12 + sum(8 + len(chunk) for _, chunk in chunks)
    output = bytearray(struct.pack("<4sII", b"glTF", 2, total))
    for chunk_type, chunk in chunks:
        output += struct.pack("<I4s", len(chunk), chunk_type)
        output += chunk
    return bytes(output)


class TripoProvider(DetailProvider):
    """Upload condition views, create a v3 multiview task, poll, and download the GLB."""

    def _require_remote_manifest(self) -> None:
        execution = self.manifest.execution
        if execution.kind != "http" or not execution.egress or execution.devices != ["remote"]:
            raise ProviderUnavailable(
                f"Tripo provider '{self.manifest.id}' must declare execution_kind='http', "
                "egress=true, and devices=['remote']."
            )

    def _api_key(self) -> str:
        api_key_env = self.manifest.settings.get("api_key_env", TRIPO_DEFAULT_API_KEY_ENV)
        if not isinstance(api_key_env, str) or not api_key_env:
            raise ProviderUnavailable("Tripo api_key_env must be a non-empty string when set.")
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise ProviderUnavailable(
                f"Tripo provider '{self.manifest.id}' has no API key in its environment.",
                {"api_key_env": api_key_env},
            )
        return api_key

    def _model(self) -> str:
        model = self.manifest.settings.get("model", TRIPO_DEFAULT_MODEL)
        if not isinstance(model, str) or model not in TRIPO_ALLOWED_MODELS:
            raise ProviderUnavailable(
                f"Tripo provider '{self.manifest.id}' must pin one of the allowed models.",
                {"allowed": list(TRIPO_ALLOWED_MODELS)},
            )
        return model

    def _output_scale(self) -> float | None:
        raw = self.manifest.settings.get("output_scale")
        if raw is None:
            return None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ProviderUnavailable("Tripo setting 'output_scale' must be a number.")
        value = float(raw)
        if not math.isfinite(value) or not 0.001 <= value <= 1_000:
            raise ProviderUnavailable("Tripo setting 'output_scale' must be between 0.001 and 1000.")
        return value

    @staticmethod
    def _envelope(response: httpx.Response, label: str) -> dict[str, Any]:
        """Parse Tripo's ``{"code": int, ...}`` envelope; non-zero codes fail."""

        content = getattr(response, "content", b"")
        if isinstance(content, (bytes, bytearray)) and len(content) > _MAX_ENVELOPE_BYTES:
            raise PipelineError(
                "tripo_protocol_error", f"Tripo {label} response exceeds the envelope size limit."
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise PipelineError(
                "tripo_protocol_error",
                f"Tripo {label} response was not JSON.",
                {"status_code": getattr(response, "status_code", None)},
            ) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("code"), int):
            raise PipelineError(
                "tripo_protocol_error", f"Tripo {label} response is missing its envelope code."
            )
        code = payload["code"]
        if code == _TRIPO_INSUFFICIENT_CREDIT_CODE:
            raise PipelineError(
                "tripo_insufficient_credit",
                _safe_message(
                    payload.get("message"),
                    "The Tripo account does not have enough credit for this task.",
                ),
                {"tripo_code": code},
            )
        if code != 0:
            raise PipelineError(
                "tripo_api_error",
                _safe_message(payload.get("message"), f"Tripo {label} request failed."),
                {"tripo_code": code, "status_code": getattr(response, "status_code", None)},
            )
        data = payload.get("data")
        if not isinstance(data, dict):
            raise PipelineError(
                "tripo_protocol_error", f"Tripo {label} response has no data object."
            )
        return data

    def _collect_views(self, invocation: ProviderInvocation) -> tuple[list[str], list[str]]:
        """Return (mapped canonical views ordered by Tripo slot, skipped views)."""

        if "front" not in invocation.condition_images:
            raise PipelineError(
                "tripo_condition_images_missing",
                "The Tripo provider requires a client-rendered 'front' condition view.",
                {"available": sorted(invocation.condition_images)},
            )
        mapped = sorted(
            (view for view in invocation.condition_images if view in _VIEW_SLOTS),
            key=lambda view: _VIEW_SLOTS[view],
        )
        skipped = sorted(set(invocation.condition_images) - set(mapped))
        if len(mapped) < 2:
            raise PipelineError(
                "tripo_insufficient_views",
                "Tripo multiview generation requires the 'front' view plus at least one of "
                "'left', 'rear', or 'right'.",
                {"available": sorted(invocation.condition_images)},
            )
        return mapped, skipped

    async def generate(
        self, invocation: ProviderInvocation, context: ProviderRunContext
    ) -> GeneratedMesh:
        self._require_remote_manifest()
        if invocation.provider_options:
            raise PipelineError(
                "provider_options_not_allowed",
                "The Tripo provider does not accept provider options.",
                {"unexpected": sorted(invocation.provider_options)},
            )
        if context.is_cancellation_requested():
            raise PipelineError("provider_cancelled", "Job was cancelled before Tripo submission.")

        api_key = self._api_key()
        model = self._model()
        output_scale = self._output_scale()
        timeout_seconds = _numeric_setting(
            self.manifest.settings, "timeout_seconds", 1_800, minimum=1, maximum=86_400
        )
        poll_interval_seconds = _numeric_setting(
            self.manifest.settings, "poll_interval_seconds", 2, minimum=0.1, maximum=60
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

        views, skipped = self._collect_views(invocation)
        warnings: list[str] = []
        if skipped:
            warnings.append(
                "Condition views without a Tripo multiview slot were not transmitted: "
                + ", ".join(skipped)
                + "."
            )
        # The prompt is intentionally not sent: no prompt parameter could be
        # confirmed on Tripo v3 multiview_to_model (see module docstring).
        warnings.append(
            "Tripo v3 multiview_to_model has no confirmed prompt parameter; "
            "the job prompt was not transmitted."
        )

        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        start = perf_counter()
        deadline = monotonic() + timeout_seconds
        try:
            async with httpx.AsyncClient(
                timeout=request_timeout_seconds,
                follow_redirects=False,
            ) as client:
                tokens: dict[str, str] = {}
                for view in views:
                    if context.is_cancellation_requested():
                        raise PipelineError(
                            "provider_cancelled", "Job was cancelled during Tripo condition upload."
                        )
                    image = context.artifacts.read_bytes(invocation.condition_images[view].id)
                    try:
                        upload_response = await client.post(
                            TRIPO_UPLOAD_URL,
                            headers=headers,
                            files={"file": (f"{view}.png", image, "image/png")},
                        )
                    except (httpx.HTTPError, TimeoutError) as exc:
                        raise PipelineError(
                            "tripo_unreachable",
                            "Tripo condition-image upload request failed.",
                            {"view": view},
                        ) from exc
                    upload = self._envelope(upload_response, "upload")
                    token = upload.get("image_token")
                    if not isinstance(token, str) or not token:
                        raise PipelineError(
                            "tripo_protocol_error",
                            "Tripo upload response did not include an image token.",
                            {"view": view},
                        )
                    tokens[view] = token
                    context.report_progress(
                        "provider_condition_uploaded",
                        f"Uploaded the '{view}' condition view to Tripo.",
                        {"view": view},
                    )

                files: list[dict[str, str]] = [{}, {}, {}, {}]
                for view in views:
                    files[_VIEW_SLOTS[view]] = {"type": "png", "file_token": tokens[view]}
                # Tripo documents face_limit for image-to-model; the first live
                # multiview run returned 1,429,458 triangles against a 500,000
                # budget, so the job's triangle constraint is forwarded as the
                # requested face budget. Unknown fields are silently ignored by
                # the API, so this can only help.
                try:
                    creation_response = await client.post(
                        f"{TRIPO_V3_BASE_URL}/generation/multiview-to-model",
                        headers=headers,
                        json={
                            "model": model,
                            "files": files,
                            "face_limit": invocation.constraints.max_triangles,
                        },
                    )
                except (httpx.HTTPError, TimeoutError) as exc:
                    raise PipelineError(
                        "tripo_unreachable", "Tripo task creation request failed."
                    ) from exc
                creation = self._envelope(creation_response, "task creation")
                task_id = creation.get("task_id")
                if not isinstance(task_id, str) or not task_id:
                    raise PipelineError(
                        "tripo_protocol_error", "Tripo task creation returned no task_id."
                    )
                task_url = f"{TRIPO_V3_BASE_URL}/tasks/{quote(task_id, safe='')}"
                context.report_progress(
                    "provider_submitted",
                    "Tripo accepted the multiview generation task.",
                    {"tripo_task_id": task_id, "tripo_model": model, "views": views},
                )

                last_status: str | None = None
                while True:
                    if context.is_cancellation_requested():
                        # Probed 2026-07-19: v3 exposes no task cancel/delete
                        # endpoint (DELETE -> 405 "use GET", POST /cancel ->
                        # 404), so cancellation is local-only.
                        context.report_progress(
                            "provider_cancel_local_only",
                            "Cancellation recorded locally; Tripo has no task-cancel endpoint, "
                            "so the remote task may still run to completion.",
                            {"tripo_task_id": task_id},
                        )
                        raise PipelineError(
                            "provider_cancelled",
                            "Job was cancelled while the Tripo task was in progress.",
                            {"tripo_task_id": task_id},
                        )
                    if monotonic() >= deadline:
                        raise PipelineError(
                            "provider_timeout",
                            f"Tripo provider '{self.manifest.id}' exceeded {timeout_seconds:g} seconds.",
                            {"tripo_task_id": task_id},
                        )
                    try:
                        status_response = await client.get(task_url, headers=headers)
                    except (httpx.HTTPError, TimeoutError) as exc:
                        raise PipelineError(
                            "tripo_unreachable",
                            "Tripo task status request failed.",
                            {"tripo_task_id": task_id},
                        ) from exc
                    task = self._envelope(status_response, "task status")
                    status = task.get("status")
                    if not isinstance(status, str) or not status:
                        raise PipelineError(
                            "tripo_protocol_error",
                            "Tripo task status response has no status string.",
                            {"tripo_task_id": task_id},
                        )
                    if status != last_status:
                        context.report_progress(
                            "provider_status",
                            f"Tripo task is {status}.",
                            {"tripo_task_id": task_id, "tripo_status": status},
                        )
                        last_status = status

                    if status == _TRIPO_SUCCESS_STATUS:
                        output = task.get("output")
                        model_url = output.get("model_url") if isinstance(output, dict) else None
                        if not isinstance(model_url, str) or not model_url.startswith("https://"):
                            raise PipelineError(
                                "tripo_protocol_error",
                                "Tripo marked the task successful without an HTTPS model_url.",
                                {"tripo_task_id": task_id},
                            )
                        # The signed URL expires after roughly five minutes, so the
                        # GLB is fetched immediately.  The Authorization header is
                        # deliberately omitted: the URL is pre-signed and the API
                        # key must not leak to the storage host.
                        try:
                            download = await client.get(model_url)
                        except (httpx.HTTPError, TimeoutError) as exc:
                            raise PipelineError(
                                "tripo_unreachable",
                                "Tripo result download failed.",
                                {"tripo_task_id": task_id},
                            ) from exc
                        declared = download.headers.get("content-length") if hasattr(
                            download.headers, "get"
                        ) else None
                        if declared:
                            try:
                                if int(declared) > max_result_bytes:
                                    raise PipelineError(
                                        "tripo_result_too_large",
                                        "Tripo result exceeds the configured GLB limit.",
                                        {"tripo_task_id": task_id, "max_result_mb": max_result_mb},
                                    )
                            except ValueError:
                                raise PipelineError(
                                    "tripo_protocol_error",
                                    "Tripo result download sent an invalid Content-Length.",
                                    {"tripo_task_id": task_id},
                                )
                        if getattr(download, "status_code", 0) != 200:
                            raise PipelineError(
                                "tripo_protocol_error",
                                "Tripo result download returned a non-200 response.",
                                {
                                    "tripo_task_id": task_id,
                                    "status_code": getattr(download, "status_code", None),
                                },
                            )
                        mesh = download.content
                        if not isinstance(mesh, (bytes, bytearray)) or not mesh:
                            raise PipelineError(
                                "tripo_protocol_error",
                                "Tripo result download returned an empty body.",
                                {"tripo_task_id": task_id},
                            )
                        mesh = bytes(mesh)
                        if len(mesh) > max_result_bytes:
                            raise PipelineError(
                                "tripo_result_too_large",
                                "Tripo result exceeds the configured GLB limit.",
                                {"tripo_task_id": task_id, "max_result_mb": max_result_mb},
                            )
                        metadata: dict[str, Any] = {
                            "tripo_task_id": task_id,
                            "tripo_model": model,
                            "condition_views": views,
                        }
                        if output_scale is not None:
                            mesh = _scale_glb_positions(mesh, output_scale)
                            metadata["output_scale"] = output_scale
                        timings = {"provider_total": round((perf_counter() - start) * 1000)}
                        return GeneratedMesh(
                            glb=mesh,
                            adherence_mode="render_conditioned",
                            model_version=f"tripo/{model}",
                            timings_ms=timings,
                            warnings=warnings,
                            metadata=metadata,
                        )
                    if status in _TRIPO_FAILURE_STATUSES:
                        raise PipelineError(
                            "tripo_task_failed",
                            f"Tripo reported the generation task as {status}.",
                            {"tripo_task_id": task_id, "tripo_status": status},
                        )
                    if status == _TRIPO_CANCELLED_STATUS:
                        raise PipelineError(
                            "provider_cancelled",
                            "Tripo cancelled the generation task remotely.",
                            {"tripo_task_id": task_id},
                        )
                    await asyncio.sleep(min(poll_interval_seconds, max(0.0, deadline - monotonic())))
        except asyncio.CancelledError:
            # Service shutdown cancels the local task; durable restart semantics
            # handle the local job record. The remote Tripo task cannot be
            # cancelled (no endpoint) and simply expires server-side.
            raise
