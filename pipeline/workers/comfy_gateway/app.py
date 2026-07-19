"""A small, deliberately narrow bridge between MeshDetail and ComfyUI.

The public service speaks ``comfy-detail-gateway/v1`` while this worker alone
speaks ComfyUI's mutable local API.  It intentionally accepts no checkpoint,
model, GPU, node, or workflow JSON from a caller: those are pinned in the
gateway configuration and its hashed API-workflow template.

This module has no CUDA dependency.  It is intended to run beside a ComfyUI
process on loopback and is tested with ``httpx.MockTransport`` rather than a
live ComfyUI installation.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import threading
import time
import tomllib
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, AsyncIterator, Literal
from urllib.parse import quote, urlparse

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field


COMFY_GATEWAY_API = "comfy-detail-gateway/v1"
PROVIDER_RESULT_API = "detail-provider-result/v1"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_IDEMPOTENCY_KEY = re.compile(r"^[A-Za-z0-9._:-]{1,256}$")
_SAFE_JOB_ID = re.compile(r"^[a-f0-9-]{36}$")
_MAX_JSON_RESPONSE_BYTES = 8 * 1024 * 1024


class GatewayError(Exception):
    """A safe, protocol-level error that can be returned to a local caller."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 422,
        transient: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.transient = transient


def _error_response(error: GatewayError) -> JSONResponse:
    return JSONResponse(
        status_code=error.status_code,
        content={
            "gateway_api": COMFY_GATEWAY_API,
            "error": {"code": error.code, "message": error.message},
        },
    )


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GatewayError("gateway_config_invalid", f"{label} must be a TOML table.", status_code=500)
    return value


def _string(value: Any, label: str, *, maximum: int = 4096) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        raise GatewayError(
            "gateway_config_invalid",
            f"{label} must be a non-empty string no longer than {maximum} characters.",
            status_code=500,
        )
    return value


def _integer(value: Any, label: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise GatewayError(
            "gateway_config_invalid",
            f"{label} must be an integer between {minimum} and {maximum}.",
            status_code=500,
        )
    return value


def _number(value: Any, label: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GatewayError("gateway_config_invalid", f"{label} must be a number.", status_code=500)
    converted = float(value)
    if not minimum <= converted <= maximum:
        raise GatewayError(
            "gateway_config_invalid",
            f"{label} must be between {minimum:g} and {maximum:g}.",
            status_code=500,
        )
    return converted


def _is_loopback_host(host: str | None) -> bool:
    return host is not None and host.casefold() in _LOOPBACK_HOSTS


def _resolve_path(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def _safe_text(value: Any, fallback: str) -> str:
    if not isinstance(value, str):
        return fallback
    return value.strip()[:2_000] or fallback


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _basic_glb_check(data: bytes, *, label: str) -> None:
    """Reject obvious non-GLB payloads before exposing them to another worker.

    The primary pipeline performs full structural and geometry validation after
    receiving a result.  The gateway only needs enough checking to enforce the
    wire contract and avoid accidentally returning a JSON/error page as a GLB.
    """

    if len(data) < 20:
        raise GatewayError("invalid_glb", f"{label} is shorter than a GLB header.")
    magic, version, declared_length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2 or declared_length != len(data):
        raise GatewayError("invalid_glb", f"{label} is not a complete glTF 2.0 binary GLB.")


def _scale_glb_positions(data: bytes, scale: float) -> bytes:
    """Uniformly scale every mesh POSITION accessor of a binary GLB.

    The pinned Hunyuan3D workflow emits geometry normalized to roughly
    ``[-1, 1]`` while the MeshDetail unit-box contract expects
    ``[-0.5, 0.5]``.  This deterministic transform keeps the normalization
    inside the gateway deployment rather than teaching every consumer a
    model-specific convention.  Only float32 VEC3 POSITION data is supported;
    anything else fails closed.
    """

    _basic_glb_check(data, label="ComfyUI output")
    offset = 12
    chunks: list[tuple[bytes, bytearray]] = []
    while offset + 8 <= len(data):
        chunk_length, chunk_type = struct.unpack_from("<I4s", data, offset)
        if offset + 8 + chunk_length > len(data):
            raise GatewayError("invalid_glb", "ComfyUI output GLB chunk exceeds its container.")
        chunks.append((chunk_type, bytearray(data[offset + 8 : offset + 8 + chunk_length])))
        offset += 8 + chunk_length
    json_index = next((i for i, (kind, _) in enumerate(chunks) if kind == b"JSON"), None)
    bin_index = next((i for i, (kind, _) in enumerate(chunks) if kind == b"BIN\x00"), None)
    if json_index is None or bin_index is None:
        raise GatewayError("invalid_glb", "ComfyUI output GLB is missing its JSON or BIN chunk.")
    try:
        gltf = json.loads(bytes(chunks[json_index][1]))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GatewayError("invalid_glb", "ComfyUI output GLB JSON chunk is invalid.") from exc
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
            raise GatewayError("invalid_glb", "ComfyUI output references a missing POSITION accessor.") from exc
        if accessor.get("componentType") != 5126 or accessor.get("type") != "VEC3" or "sparse" in accessor:
            raise GatewayError(
                "invalid_glb", "ComfyUI output POSITION accessor is not plain float32 VEC3 data."
            )
        try:
            view = buffer_views[int(accessor["bufferView"])]
        except (KeyError, IndexError, TypeError) as exc:
            raise GatewayError("invalid_glb", "ComfyUI output POSITION accessor has no buffer view.") from exc
        if view.get("buffer", 0) != 0:
            raise GatewayError("invalid_glb", "ComfyUI output POSITION data is outside the GLB BIN chunk.")
        stride = int(view.get("byteStride", 12))
        base = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
        count = int(accessor["count"])
        if stride < 12 or base < 0 or count < 0 or base + (count - 1) * stride + 12 > len(binary):
            raise GatewayError("invalid_glb", "ComfyUI output POSITION accessor exceeds the BIN chunk.")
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


@dataclass(frozen=True, slots=True)
class InputBinding:
    """A config-owned dynamic value inserted into an exported API workflow."""

    source: str
    node_id: str
    input_name: str


# The canonical six-view names produced by the Blender multiview conditioner.
_CONDITION_VIEW_NAMES = ("front", "rear", "left", "right", "top", "bottom")
_ENQUEUE_CLAIM = "__enqueueing__"


@dataclass(frozen=True, slots=True)
class ConditionerConfig:
    """A pinned local mesh-to-multiview render stage.

    ``blender_multiview`` runs the repository's headless Blender conditioner on
    the staged source GLB and verifies its hash-checked condition manifest
    before any view PNG is bound into the pinned workflow.  ``external_command``
    exists so tests can substitute a deterministic stub without Blender; it must
    produce the same manifest contract.
    """

    kind: str
    command_template: tuple[str, ...]
    resolution: int
    timeout_seconds: float

    def build_command(self, source: Path, output: Path) -> list[str]:
        replacements = {
            "{source}": str(source),
            "{output}": str(output),
            "{resolution}": str(self.resolution),
        }
        return [replacements.get(part, part) for part in self.command_template]


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    config_path: Path
    listen_host: str
    listen_port: int
    data_dir: Path
    max_upload_bytes: int
    max_condition_bytes: int
    max_result_bytes: int
    comfy_base_url: str
    comfy_input_dir: Path
    request_timeout_seconds: float
    workflow_manifest: str
    workflow_template: dict[str, Any]
    workflow_sha256: str
    output_node_id: str
    output_key: str
    result_adherence_mode: str
    result_model_version: str
    require_source_mesh_binding: bool
    bindings: tuple[InputBinding, ...]
    conditioner: ConditionerConfig | None
    condition_image_views: tuple[str, ...]
    output_scale: float | None


def _validate_comfy_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not _is_loopback_host(parsed.hostname):
        raise GatewayError(
            "gateway_config_invalid",
            "comfy.base_url must be an absolute loopback HTTP(S) URL.",
            status_code=500,
        )
    if parsed.params or parsed.query or parsed.fragment:
        raise GatewayError(
            "gateway_config_invalid",
            "comfy.base_url must not contain params, a query, or a fragment.",
            status_code=500,
        )
    return url.rstrip("/")


def _load_workflow_template(
    template_path: Path,
    expected_sha256: str,
    bindings: tuple[InputBinding, ...],
    output_node_id: str,
) -> dict[str, Any]:
    if not template_path.is_file():
        raise GatewayError(
            "gateway_config_invalid",
            f"workflow.template_path does not exist: {template_path}",
            status_code=500,
        )
    source = template_path.read_bytes()
    actual_sha256 = hashlib.sha256(source).hexdigest()
    if actual_sha256 != expected_sha256:
        raise GatewayError(
            "gateway_config_invalid",
            "workflow.template_sha256 does not match the exported API workflow file.",
            status_code=500,
        )
    try:
        workflow = json.loads(source)
    except json.JSONDecodeError as exc:
        raise GatewayError(
            "gateway_config_invalid",
            "workflow.template_path is not valid JSON.",
            status_code=500,
        ) from exc
    if not isinstance(workflow, dict) or not workflow:
        raise GatewayError(
            "gateway_config_invalid",
            "workflow.template_path must be a non-empty ComfyUI API workflow object.",
            status_code=500,
        )
    if output_node_id not in workflow:
        raise GatewayError(
            "gateway_config_invalid",
            "workflow.output_node_id is not present in the API workflow.",
            status_code=500,
        )
    for binding in bindings:
        node = workflow.get(binding.node_id)
        if not isinstance(node, dict):
            raise GatewayError(
                "gateway_config_invalid",
                f"workflow binding node '{binding.node_id}' is not present in the API workflow.",
                status_code=500,
            )
        inputs = node.get("inputs")
        if not isinstance(inputs, dict) or binding.input_name not in inputs:
            raise GatewayError(
                "gateway_config_invalid",
                f"workflow binding {binding.node_id}.{binding.input_name} is not an existing workflow input.",
                status_code=500,
            )
    return workflow


def load_config(path: str | Path) -> GatewayConfig:
    """Load an immutable, loopback-only gateway configuration from TOML."""

    config_path = Path(path).expanduser().resolve()
    try:
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise GatewayError(
            "gateway_config_invalid", f"Could not load gateway configuration: {exc}", status_code=500
        ) from exc

    server = _mapping(raw.get("server"), "server")
    listen_host = _string(server.get("host", "127.0.0.1"), "server.host", maximum=255)
    if not _is_loopback_host(listen_host):
        raise GatewayError(
            "gateway_config_invalid",
            "server.host must be a loopback address; this gateway is never a network listener.",
            status_code=500,
        )
    listen_port = _integer(server.get("port", 8190), "server.port", minimum=1, maximum=65535)
    data_dir = _resolve_path(_string(server.get("data_dir", "./.comfy-detail-gateway"), "server.data_dir"), config_path)
    max_upload_bytes = _integer(
        server.get("max_upload_mb", 256), "server.max_upload_mb", minimum=1, maximum=1024
    ) * 1024 * 1024
    max_condition_bytes = _integer(
        server.get("max_condition_mb", 8), "server.max_condition_mb", minimum=1, maximum=64
    ) * 1024 * 1024
    max_result_bytes = _integer(
        # Results are returned inline as base64, so a very large value becomes
        # a disproportionately large JSON response.  Keep the worker's hard
        # ceiling aligned with the control-plane's normal 256 MiB budget.
        server.get("max_result_mb", 256), "server.max_result_mb", minimum=1, maximum=256
    ) * 1024 * 1024

    comfy = _mapping(raw.get("comfy"), "comfy")
    comfy_base_url = _validate_comfy_url(_string(comfy.get("base_url"), "comfy.base_url"))
    comfy_input_dir = _resolve_path(_string(comfy.get("input_dir"), "comfy.input_dir"), config_path)
    request_timeout_seconds = _number(
        comfy.get("request_timeout_seconds", 30),
        "comfy.request_timeout_seconds",
        minimum=1,
        maximum=300,
    )

    workflow_section = _mapping(raw.get("workflow"), "workflow")
    workflow_manifest = _string(workflow_section.get("manifest"), "workflow.manifest", maximum=4096)
    template_path = _resolve_path(
        _string(workflow_section.get("template_path"), "workflow.template_path"), config_path
    )
    template_sha256 = _string(
        workflow_section.get("template_sha256"), "workflow.template_sha256", maximum=64
    ).casefold()
    if not re.fullmatch(r"[a-f0-9]{64}", template_sha256):
        raise GatewayError(
            "gateway_config_invalid", "workflow.template_sha256 must be a SHA-256 hex digest.", status_code=500
        )
    output_node_id = _string(workflow_section.get("output_node_id"), "workflow.output_node_id", maximum=512)
    output_key = _string(workflow_section.get("output_key", "mesh"), "workflow.output_key", maximum=512)
    result_adherence_mode = _string(
        workflow_section.get("adherence_mode", "unconstrained"), "workflow.adherence_mode", maximum=128
    )
    result_model_version = _string(
        workflow_section.get("model_version", workflow_manifest), "workflow.model_version", maximum=512
    )
    require_source_mesh_binding = workflow_section.get("require_source_mesh_binding", True)
    if not isinstance(require_source_mesh_binding, bool):
        raise GatewayError(
            "gateway_config_invalid", "workflow.require_source_mesh_binding must be true or false.", status_code=500
        )
    output_scale: float | None = None
    if "output_scale" in workflow_section:
        output_scale = _number(
            workflow_section.get("output_scale"), "workflow.output_scale", minimum=1e-6, maximum=1e6
        )

    conditioner: ConditionerConfig | None = None
    raw_conditioner = raw.get("conditioner")
    if raw_conditioner is not None:
        conditioner_section = _mapping(raw_conditioner, "conditioner")
        conditioner_kind = _string(conditioner_section.get("kind", "blender_multiview"), "conditioner.kind", maximum=64)
        conditioner_resolution = _integer(
            conditioner_section.get("resolution", 512), "conditioner.resolution", minimum=64, maximum=2048
        )
        conditioner_timeout = _number(
            conditioner_section.get("timeout_seconds", 300),
            "conditioner.timeout_seconds",
            minimum=10,
            maximum=1800,
        )
        if conditioner_kind == "blender_multiview":
            blender_path = _resolve_path(
                _string(conditioner_section.get("blender_path"), "conditioner.blender_path"), config_path
            )
            conditioner_script = _resolve_path(
                _string(conditioner_section.get("script_path"), "conditioner.script_path"), config_path
            )
            for label, executable_path in (("conditioner.blender_path", blender_path), ("conditioner.script_path", conditioner_script)):
                if not executable_path.is_file():
                    raise GatewayError(
                        "gateway_config_invalid", f"{label} does not exist: {executable_path}", status_code=500
                    )
            command_template = (
                str(blender_path),
                "--background",
                "--factory-startup",
                "--python",
                str(conditioner_script),
                "--",
                "--source",
                "{source}",
                "--output",
                "{output}",
                "--resolution",
                "{resolution}",
            )
        elif conditioner_kind == "external_command":
            raw_command = conditioner_section.get("command")
            if not isinstance(raw_command, list) or not raw_command or not all(
                isinstance(part, str) and part for part in raw_command
            ):
                raise GatewayError(
                    "gateway_config_invalid",
                    "conditioner.command must be a non-empty array of strings.",
                    status_code=500,
                )
            command_template = tuple(raw_command)
        else:
            raise GatewayError(
                "gateway_config_invalid",
                "conditioner.kind must be 'blender_multiview' or 'external_command'.",
                status_code=500,
            )
        conditioner = ConditionerConfig(
            kind=conditioner_kind,
            command_template=command_template,
            resolution=conditioner_resolution,
            timeout_seconds=conditioner_timeout,
        )

    raw_bindings = workflow_section.get("bindings", [])
    if not isinstance(raw_bindings, list):
        raise GatewayError(
            "gateway_config_invalid", "workflow.bindings must be an array of TOML tables.", status_code=500
        )
    bindings: list[InputBinding] = []
    seen_targets: set[tuple[str, str]] = set()
    allowed_sources = {
        "source_mesh_filename",
        "condition_manifest_filename",
        "prompt",
        "seed",
        "quality_profile",
        "condition_json",
    }
    condition_image_views: list[str] = []
    for index, raw_binding in enumerate(raw_bindings):
        binding = _mapping(raw_binding, f"workflow.bindings[{index}]")
        source = _string(binding.get("source"), f"workflow.bindings[{index}].source", maximum=256)
        if source.startswith("condition_image."):
            view_name = source.removeprefix("condition_image.")
            if view_name not in _CONDITION_VIEW_NAMES:
                raise GatewayError(
                    "gateway_config_invalid",
                    f"workflow.bindings[{index}].source names an unknown condition view '{view_name}'.",
                    status_code=500,
                )
            # A condition_image binding can be satisfied either by uploaded
            # client renders (e.g. the Cube editor's own selection renders) or
            # by the configured [conditioner] fallback; neither is mandatory at
            # config time, so no conditioner requirement is enforced here.
            if view_name not in condition_image_views:
                condition_image_views.append(view_name)
        elif source not in allowed_sources and not source.startswith("condition."):
            raise GatewayError(
                "gateway_config_invalid",
                f"workflow.bindings[{index}].source is not an allowed dynamic source.",
                status_code=500,
            )
        if source.startswith("condition.") and not re.fullmatch(r"condition\.[A-Za-z_][A-Za-z0-9_]{0,127}", source):
            raise GatewayError(
                "gateway_config_invalid",
                f"workflow.bindings[{index}].source has an invalid condition field name.",
                status_code=500,
            )
        node_id = _string(binding.get("node_id"), f"workflow.bindings[{index}].node_id", maximum=512)
        input_name = _string(
            binding.get("input_name"), f"workflow.bindings[{index}].input_name", maximum=512
        )
        if (node_id, input_name) in seen_targets:
            raise GatewayError(
                "gateway_config_invalid",
                f"workflow.bindings configures {node_id}.{input_name} more than once.",
                status_code=500,
            )
        seen_targets.add((node_id, input_name))
        bindings.append(InputBinding(source=source, node_id=node_id, input_name=input_name))
    bound_bindings = tuple(bindings)
    workflow_template = _load_workflow_template(
        template_path, template_sha256, bound_bindings, output_node_id
    )
    return GatewayConfig(
        config_path=config_path,
        listen_host=listen_host,
        listen_port=listen_port,
        data_dir=data_dir,
        max_upload_bytes=max_upload_bytes,
        max_condition_bytes=max_condition_bytes,
        max_result_bytes=max_result_bytes,
        comfy_base_url=comfy_base_url,
        comfy_input_dir=comfy_input_dir,
        request_timeout_seconds=request_timeout_seconds,
        workflow_manifest=workflow_manifest,
        workflow_template=workflow_template,
        workflow_sha256=template_sha256,
        output_node_id=output_node_id,
        output_key=output_key,
        result_adherence_mode=result_adherence_mode,
        result_model_version=result_model_version,
        require_source_mesh_binding=require_source_mesh_binding,
        bindings=bound_bindings,
        conditioner=conditioner,
        condition_image_views=tuple(condition_image_views),
        output_scale=output_scale,
    )


@dataclass(frozen=True, slots=True)
class JobRecord:
    job_id: str
    idempotency_key: str
    request_digest: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    comfy_prompt_id: str | None
    created_ms: int
    updated_ms: int
    message: str | None
    error_code: str | None
    result_filename: str | None
    result_sha256: str | None
    result_size: int | None


class JobStore:
    """Small durable idempotency/status store with no third-party dependency."""

    def __init__(self, data_dir: Path) -> None:
        data_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = data_dir
        self._connection = sqlite3.connect(data_dir / "gateway.sqlite3", check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    request_digest TEXT NOT NULL,
                    status TEXT NOT NULL,
                    comfy_prompt_id TEXT,
                    created_ms INTEGER NOT NULL,
                    updated_ms INTEGER NOT NULL,
                    message TEXT,
                    error_code TEXT,
                    result_filename TEXT,
                    result_sha256 TEXT,
                    result_size INTEGER
                )
                """
            )

    @staticmethod
    def _record(row: sqlite3.Row | None) -> JobRecord | None:
        if row is None:
            return None
        return JobRecord(
            job_id=str(row["job_id"]),
            idempotency_key=str(row["idempotency_key"]),
            request_digest=str(row["request_digest"]),
            status=str(row["status"]),  # type: ignore[arg-type]
            comfy_prompt_id=row["comfy_prompt_id"],
            created_ms=int(row["created_ms"]),
            updated_ms=int(row["updated_ms"]),
            message=row["message"],
            error_code=row["error_code"],
            result_filename=row["result_filename"],
            result_sha256=row["result_sha256"],
            result_size=int(row["result_size"]) if row["result_size"] is not None else None,
        )

    def _get(self, where: str, value: str) -> JobRecord | None:
        with self._lock:
            row = self._connection.execute(f"SELECT * FROM jobs WHERE {where} = ?", (value,)).fetchone()
        return self._record(row)

    def has_active_jobs(self) -> bool:
        """True while any gateway job is queued or running on ComfyUI."""

        with self._lock:
            row = self._connection.execute(
                "SELECT 1 FROM jobs WHERE status IN ('queued', 'running') LIMIT 1"
            ).fetchone()
        return row is not None

    def get(self, job_id: str) -> JobRecord | None:
        return self._get("job_id", job_id)

    def get_for_idempotency_key(self, idempotency_key: str) -> JobRecord | None:
        return self._get("idempotency_key", idempotency_key)

    def create(self, job_id: str, idempotency_key: str, request_digest: str) -> JobRecord:
        now = round(time.time() * 1000)
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO jobs(job_id, idempotency_key, request_digest, status, created_ms, updated_ms)
                VALUES (?, ?, ?, 'queued', ?, ?)
                """,
                (job_id, idempotency_key, request_digest, now, now),
            )
        record = self.get(job_id)
        assert record is not None
        return record

    def _update(self, job_id: str, sql: str, values: tuple[Any, ...]) -> JobRecord:
        now = round(time.time() * 1000)
        with self._lock, self._connection:
            self._connection.execute(sql, (*values, now, job_id))
        record = self.get(job_id)
        if record is None:
            raise RuntimeError("attempted to update an unknown gateway job")
        return record

    def set_prompt_id(self, job_id: str, prompt_id: str) -> JobRecord:
        return self._update(
            job_id,
            "UPDATE jobs SET comfy_prompt_id = ?, status = 'queued', message = NULL, error_code = NULL, updated_ms = ? WHERE job_id = ?",
            (prompt_id,),
        )

    def try_claim_enqueue(self, job_id: str) -> bool:
        """Atomically claim the single enqueue slot for a conditioned job."""

        now = round(time.time() * 1000)
        with self._lock, self._connection:
            cursor = self._connection.execute(
                "UPDATE jobs SET comfy_prompt_id = ?, updated_ms = ? WHERE job_id = ? AND comfy_prompt_id IS NULL AND status = 'queued'",
                (_ENQUEUE_CLAIM, now, job_id),
            )
        return cursor.rowcount == 1

    def release_enqueue_claim(self, job_id: str) -> None:
        now = round(time.time() * 1000)
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE jobs SET comfy_prompt_id = NULL, updated_ms = ? WHERE job_id = ? AND comfy_prompt_id = ?",
                (now, job_id, _ENQUEUE_CLAIM),
            )

    def set_failed_if_active(self, job_id: str, code: str, message: str) -> JobRecord | None:
        """Fail a job unless it already reached a terminal state (e.g. cancelled)."""

        now = round(time.time() * 1000)
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE jobs SET status = 'failed', message = ?, error_code = ?, updated_ms = ? WHERE job_id = ? AND status IN ('queued', 'running')",
                (_safe_text(message, "ComfyUI gateway job failed."), code[:128], now, job_id),
            )
        return self.get(job_id)

    def set_running(self, job_id: str) -> JobRecord:
        return self._update(
            job_id,
            "UPDATE jobs SET status = 'running', message = NULL, updated_ms = ? WHERE job_id = ?",
            (),
        )

    def set_failed(self, job_id: str, code: str, message: str) -> JobRecord:
        return self._update(
            job_id,
            "UPDATE jobs SET status = 'failed', message = ?, error_code = ?, updated_ms = ? WHERE job_id = ?",
            (_safe_text(message, "ComfyUI gateway job failed."), code[:128]),
        )

    def set_cancelled(self, job_id: str, message: str) -> JobRecord:
        return self._update(
            job_id,
            "UPDATE jobs SET status = 'cancelled', message = ?, updated_ms = ? WHERE job_id = ?",
            (_safe_text(message, "ComfyUI gateway job was cancelled."),),
        )

    def set_succeeded(
        self, job_id: str, filename: str, sha256: str, size: int, message: str | None = None
    ) -> JobRecord:
        return self._update(
            job_id,
            """
            UPDATE jobs
            SET status = 'succeeded', message = ?, error_code = NULL, result_filename = ?,
                result_sha256 = ?, result_size = ?, updated_ms = ?
            WHERE job_id = ?
            """,
            (message, filename, sha256, size),
        )


class _Invocation(BaseModel):
    """Only the input values the configured workflow is allowed to consume."""

    model_config = ConfigDict(extra="allow")

    job_id: str = Field(min_length=1, max_length=256)
    prompt: str = Field(min_length=1, max_length=8_000)
    seed: int | None = None
    quality_profile: str = Field(min_length=1, max_length=128)
    provider_options: dict[str, Any] = Field(default_factory=dict)


class _CancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="cancelled_by_local_service", min_length=1, max_length=512)


class _ComfyClient:
    """Minimal client for the stable local ComfyUI server endpoints used here."""

    def __init__(self, config: GatewayConfig, transport: httpx.AsyncBaseTransport | None) -> None:
        self._config = config
        self._transport = transport

    @asynccontextmanager
    async def _client(self) -> AsyncIterator[httpx.AsyncClient]:
        async with httpx.AsyncClient(
            base_url=self._config.comfy_base_url,
            timeout=self._config.request_timeout_seconds,
            follow_redirects=False,
            trust_env=False,
            transport=self._transport,
        ) as client:
            yield client

    @staticmethod
    def _json(response: httpx.Response, *, label: str) -> dict[str, Any]:
        content_length = response.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > _MAX_JSON_RESPONSE_BYTES:
                    raise GatewayError("comfy_protocol_error", f"ComfyUI {label} response is too large.", status_code=502)
            except ValueError as exc:
                raise GatewayError("comfy_protocol_error", f"ComfyUI {label} response has invalid length.", status_code=502) from exc
        if response.status_code < 200 or response.status_code >= 300:
            raise GatewayError(
                "comfy_unavailable",
                f"ComfyUI {label} request failed with HTTP {response.status_code}.",
                status_code=502,
                transient=True,
            )
        if len(response.content) > _MAX_JSON_RESPONSE_BYTES:
            raise GatewayError("comfy_protocol_error", f"ComfyUI {label} response is too large.", status_code=502)
        try:
            payload = response.json()
        except ValueError as exc:
            raise GatewayError("comfy_protocol_error", f"ComfyUI {label} response is not JSON.", status_code=502) from exc
        if not isinstance(payload, dict):
            raise GatewayError("comfy_protocol_error", f"ComfyUI {label} response is not an object.", status_code=502)
        return payload

    async def enqueue(self, workflow: dict[str, Any], client_id: str) -> str:
        try:
            async with self._client() as client:
                response = await client.post("/prompt", json={"prompt": workflow, "client_id": client_id})
        except httpx.HTTPError as exc:
            raise GatewayError(
                "comfy_unavailable", "Could not reach the loopback ComfyUI /prompt endpoint.", status_code=502, transient=True
            ) from exc
        payload = self._json(response, label="/prompt")
        prompt_id = payload.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id or len(prompt_id) > 256:
            # ComfyUI returns node_errors when validation rejects a workflow. Do
            # not echo arbitrary node data to the API client.
            raise GatewayError(
                "comfy_prompt_rejected",
                _safe_text(payload.get("error"), "ComfyUI rejected the pinned workflow submission."),
                status_code=422,
            )
        return prompt_id

    async def history(self, prompt_id: str) -> dict[str, Any] | None:
        try:
            async with self._client() as client:
                response = await client.get(f"/history/{quote(prompt_id, safe='')}")
        except httpx.HTTPError as exc:
            raise GatewayError(
                "comfy_unavailable", "Could not reach the loopback ComfyUI /history endpoint.", status_code=502, transient=True
            ) from exc
        payload = self._json(response, label="/history")
        entry = payload.get(prompt_id)
        if entry is None:
            return None
        if not isinstance(entry, dict):
            raise GatewayError("comfy_protocol_error", "ComfyUI history entry is not an object.", status_code=502)
        return entry

    async def queue_state(self, prompt_id: str) -> Literal["queued", "running"] | None:
        """Best-effort refinement; old ComfyUI builds may not expose /queue."""

        try:
            async with self._client() as client:
                response = await client.get("/queue")
        except httpx.HTTPError:
            return None
        if response.status_code < 200 or response.status_code >= 300:
            return None
        try:
            payload = response.json()
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None

        def contains_prompt(value: Any) -> bool:
            if isinstance(value, list):
                return any(
                    (isinstance(item, list) and len(item) > 1 and item[1] == prompt_id)
                    or contains_prompt(item)
                    for item in value
                )
            if isinstance(value, dict):
                return any(contains_prompt(item) for item in value.values())
            return False

        if contains_prompt(payload.get("queue_running")):
            return "running"
        if contains_prompt(payload.get("queue_pending")):
            return "queued"
        return None

    async def fetch_output(self, filename: str, subfolder: str) -> bytes:
        try:
            async with self._client() as client:
                async with client.stream(
                    "GET",
                    "/view",
                    params={"filename": filename, "subfolder": subfolder, "type": "output"},
                ) as response:
                    if response.status_code < 200 or response.status_code >= 300:
                        raise GatewayError(
                            "comfy_output_unavailable",
                            f"ComfyUI /view returned HTTP {response.status_code} for the mesh output.",
                            status_code=502,
                            transient=True,
                        )
                    content_length = response.headers.get("content-length")
                    if content_length is not None:
                        try:
                            if int(content_length) > self._config.max_result_bytes:
                                raise GatewayError(
                                    "comfy_output_too_large",
                                    "ComfyUI output exceeds the configured GLB result limit.",
                                    status_code=422,
                                )
                        except ValueError as exc:
                            raise GatewayError(
                                "comfy_protocol_error", "ComfyUI /view response has invalid length.", status_code=502
                            ) from exc
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > self._config.max_result_bytes:
                            raise GatewayError(
                                "comfy_output_too_large",
                                "ComfyUI output exceeds the configured GLB result limit.",
                                status_code=422,
                            )
                        chunks.append(chunk)
                    return b"".join(chunks)
        except httpx.HTTPError as exc:
            raise GatewayError(
                "comfy_output_unavailable", "Could not download the ComfyUI GLB output.", status_code=502, transient=True
            ) from exc

    async def free(self) -> None:
        """Ask ComfyUI to unload warm models and release allocator memory.

        This mirrors scripts/Unload-ComfyUi3dWorker.ps1, which POSTs
        ``{"unload_models": true, "free_memory": true}`` to the native ``/free``
        endpoint once the queue has been observed idle.
        """

        try:
            async with self._client() as client:
                response = await client.post(
                    "/free", json={"unload_models": True, "free_memory": True}
                )
        except httpx.HTTPError as exc:
            raise GatewayError(
                "comfy_unavailable",
                "Could not reach the loopback ComfyUI /free endpoint.",
                status_code=502,
                transient=True,
            ) from exc
        if response.status_code < 200 or response.status_code >= 300:
            raise GatewayError(
                "comfy_unavailable",
                f"ComfyUI /free request failed with HTTP {response.status_code}.",
                status_code=502,
                transient=True,
            )

    async def cancel(self, prompt_id: str) -> None:
        """Best-effort queued deletion plus the required running-workflow interrupt."""

        try:
            async with self._client() as client:
                # Current ComfyUI queue semantics allow deleting an identified
                # pending prompt.  The interrupt is still sent so a running
                # prompt is stopped as well; both requests are intentionally
                # idempotent from this gateway's point of view.
                await client.post("/queue", json={"delete": [prompt_id]})
                interrupt = await client.post("/interrupt", json={})
        except httpx.HTTPError as exc:
            raise GatewayError(
                "comfy_cancel_unavailable",
                "Could not forward cancellation to the loopback ComfyUI worker.",
                status_code=502,
                transient=True,
            ) from exc
        if interrupt.status_code < 200 or interrupt.status_code >= 300:
            raise GatewayError(
                "comfy_cancel_unavailable",
                f"ComfyUI /interrupt returned HTTP {interrupt.status_code}.",
                status_code=502,
                transient=True,
            )


def _relative_input_path(job_id: str, filename: str) -> str:
    return f"meshdetail/{job_id}/{filename}"


def _safe_output_reference(entry: Any) -> tuple[str, str]:
    if not isinstance(entry, dict):
        raise GatewayError("comfy_protocol_error", "Configured ComfyUI output entry is not an object.", status_code=502)
    filename = entry.get("filename")
    subfolder = entry.get("subfolder", "")
    output_type = entry.get("type", "output")
    if not isinstance(filename, str) or not filename or len(filename) > 512:
        raise GatewayError("comfy_protocol_error", "ComfyUI output has no safe filename.", status_code=502)
    if not filename.casefold().endswith(".glb") or "/" in filename or "\\" in filename:
        raise GatewayError("comfy_protocol_error", "Configured ComfyUI output is not a single GLB filename.", status_code=502)
    if not isinstance(subfolder, str) or len(subfolder) > 1_024 or "\\" in subfolder:
        raise GatewayError("comfy_protocol_error", "ComfyUI output has an unsafe subfolder.", status_code=502)
    parts = PurePosixPath(subfolder).parts
    if PurePosixPath(subfolder).is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise GatewayError("comfy_protocol_error", "ComfyUI output has an unsafe subfolder.", status_code=502)
    if output_type != "output":
        raise GatewayError("comfy_protocol_error", "ComfyUI output must be in its output directory.", status_code=502)
    return filename, subfolder


class GatewayService:
    def __init__(self, config: GatewayConfig, *, comfy_transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.config = config
        self.store = JobStore(config.data_dir)
        self.comfy = _ComfyClient(config, comfy_transport)
        (config.data_dir / "results").mkdir(parents=True, exist_ok=True)
        (config.data_dir / "pending").mkdir(parents=True, exist_ok=True)
        (config.data_dir / "conditions").mkdir(parents=True, exist_ok=True)
        config.comfy_input_dir.mkdir(parents=True, exist_ok=True)
        self._conditioning_processes: dict[str, subprocess.Popen[bytes] | None] = {}
        self._conditioning_lock = threading.Lock()

    @property
    def _has_source_mesh_binding(self) -> bool:
        # A condition_image binding is mesh conditioning: the bound PNGs are
        # deterministic renders of the staged source mesh, so the selection
        # genuinely constrains the generated output.
        return any(
            binding.source == "source_mesh_filename" or binding.source.startswith("condition_image.")
            for binding in self.config.bindings
        )

    @property
    def _needs_conditioning(self) -> bool:
        return self.config.conditioner is not None and bool(self.config.condition_image_views)

    def _pending_path(self, job_id: str) -> Path:
        return self.config.data_dir / "pending" / f"{job_id}.json"

    def _conditions_dir(self, job_id: str) -> Path:
        return self.config.data_dir / "conditions" / job_id

    def _conditioning_worker(self, job_id: str, source_path: Path) -> None:
        """Run the pinned conditioner in a plain thread and leave durable markers.

        The thread never enqueues to ComfyUI itself; the poll-driven ``_refresh``
        performs the enqueue once the hash-verified condition package is ready.
        """

        conditioner = self.config.conditioner
        assert conditioner is not None
        conditions_dir = self._conditions_dir(job_id)
        renders_dir = conditions_dir / "renders"
        log_path = conditions_dir / "conditioner.log"
        ready_path = conditions_dir / "ready.json"
        error_path = conditions_dir / "error.json"
        try:
            renders_dir.mkdir(parents=True, exist_ok=True)
            command = conditioner.build_command(source_path, renders_dir)
            with log_path.open("wb") as log_handle:
                process = subprocess.Popen(
                    command,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    cwd=str(self.config.config_path.parent),
                )
                with self._conditioning_lock:
                    self._conditioning_processes[job_id] = process
                try:
                    return_code = process.wait(timeout=conditioner.timeout_seconds)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=30)
                    raise RuntimeError(
                        f"conditioner exceeded its {conditioner.timeout_seconds:g}s timeout"
                    )
            if return_code != 0:
                raise RuntimeError(f"conditioner exited with code {return_code}")

            from workers.conditioners.manifest_contract import verify_condition_package

            manifest_path = renders_dir / "condition-manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            verify_condition_package(manifest, renders_dir)

            staged_images: dict[str, str] = {}
            input_root = self.config.comfy_input_dir.resolve()
            for view in self.config.condition_image_views:
                relative = _relative_input_path(job_id, f"condition-{view}.png")
                destination = (input_root / Path(relative)).resolve()
                if input_root not in destination.parents:
                    raise RuntimeError("condition image staging escaped the ComfyUI input directory")
                shutil.copyfile(renders_dir / f"{view}.png", destination)
                staged_images[view] = relative
            ready_path.write_text(
                json.dumps({"images": staged_images, "manifest": "renders/condition-manifest.json"}),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001 - the marker is the error channel
            reason = _safe_text(str(exc), "Mesh conditioning failed.")
            try:
                error_path.write_text(json.dumps({"error": reason}), encoding="utf-8")
            except OSError:
                pass
            self.store.set_failed_if_active(job_id, "conditioning_failed", reason)
        finally:
            with self._conditioning_lock:
                self._conditioning_processes.pop(job_id, None)

    def _cancel_conditioning(self, job_id: str) -> None:
        with self._conditioning_lock:
            process = self._conditioning_processes.get(job_id)
        if process is not None and process.poll() is None:
            process.kill()

    @staticmethod
    async def _read_upload(upload: UploadFile, maximum_bytes: int, label: str) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await upload.read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > maximum_bytes:
                raise GatewayError(
                    "upload_too_large", f"{label} exceeds the configured upload limit.", status_code=413
                )
            chunks.append(chunk)
        return b"".join(chunks)

    @staticmethod
    def _parse_invocation(raw: str) -> _Invocation:
        if len(raw.encode("utf-8")) > 128 * 1024:
            raise GatewayError("invalid_invocation", "Invocation JSON is too large.")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise GatewayError("invalid_invocation", "Invocation is not valid JSON.") from exc
        if not isinstance(value, dict):
            raise GatewayError("invalid_invocation", "Invocation must be a JSON object.")
        try:
            return _Invocation.model_validate(value)
        except ValueError as exc:
            raise GatewayError("invalid_invocation", "Invocation does not match the gateway input contract.") from exc

    @staticmethod
    def _parse_conditions(raw: bytes) -> dict[str, Any]:
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GatewayError("invalid_condition_manifest", "Condition manifest is not valid JSON.") from exc
        if not isinstance(value, dict):
            raise GatewayError("invalid_condition_manifest", "Condition manifest must be a JSON object.")
        return value

    def _request_digest(
        self,
        source_mesh: bytes,
        condition_manifest: bytes,
        invocation: _Invocation,
        workflow_manifest: str,
        client_images: dict[str, bytes] | None = None,
    ) -> str:
        digest = hashlib.sha256()
        digest.update(b"source\0")
        digest.update(hashlib.sha256(source_mesh).digest())
        digest.update(b"condition\0")
        digest.update(hashlib.sha256(condition_manifest).digest())
        digest.update(b"invocation\0")
        digest.update(_canonical_json(invocation.model_dump(mode="json")))
        digest.update(b"workflow\0")
        digest.update(workflow_manifest.encode("utf-8"))
        for view in sorted(client_images or {}):
            digest.update(f"condition_image.{view}\0".encode("utf-8"))
            digest.update(hashlib.sha256(client_images[view]).digest())
        return digest.hexdigest()

    def _stage_inputs(self, job_id: str, source_mesh: bytes, condition_manifest: bytes) -> tuple[str, str]:
        if not _SAFE_JOB_ID.fullmatch(job_id):
            raise RuntimeError("gateway generated an invalid job id")
        source_relative = _relative_input_path(job_id, "source.glb")
        conditions_relative = _relative_input_path(job_id, "conditions.json")
        root = self.config.comfy_input_dir.resolve()
        source_path = (root / Path(source_relative)).resolve()
        conditions_path = (root / Path(conditions_relative)).resolve()
        if root not in source_path.parents or root not in conditions_path.parents:
            raise RuntimeError("gateway staging path escaped the configured ComfyUI input directory")
        source_path.parent.mkdir(parents=True, exist_ok=True)
        for destination, content in ((source_path, source_mesh), (conditions_path, condition_manifest)):
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(content)
            os.replace(temporary, destination)
        return source_relative, conditions_relative

    def _stage_condition_images(self, job_id: str, images: dict[str, bytes]) -> dict[str, str]:
        """Stage caller-supplied view renders below the job's ComfyUI input directory."""

        if not _SAFE_JOB_ID.fullmatch(job_id):
            raise RuntimeError("gateway generated an invalid job id")
        root = self.config.comfy_input_dir.resolve()
        staged: dict[str, str] = {}
        for view, content in images.items():
            relative = _relative_input_path(job_id, f"condition-{view}.png")
            destination = (root / Path(relative)).resolve()
            if root not in destination.parents:
                raise RuntimeError("gateway staging path escaped the configured ComfyUI input directory")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            temporary.write_bytes(content)
            os.replace(temporary, destination)
            staged[view] = relative
        return staged

    def _value_for_binding(
        self,
        source: str,
        *,
        source_mesh_filename: str,
        condition_manifest_filename: str,
        invocation: _Invocation,
        conditions: dict[str, Any],
        condition_images: dict[str, str],
    ) -> Any:
        if source == "source_mesh_filename":
            return source_mesh_filename
        if source == "condition_manifest_filename":
            return condition_manifest_filename
        if source.startswith("condition_image."):
            view = source.removeprefix("condition_image.")
            staged = condition_images.get(view)
            if staged is None:
                raise GatewayError(
                    "conditioning_failed", f"The '{view}' condition render is not available for this job."
                )
            return staged
        if source == "prompt":
            return invocation.prompt
        if source == "seed":
            if invocation.seed is None:
                raise GatewayError("invalid_invocation", "The pinned workflow requires a concrete seed.")
            return invocation.seed
        if source == "quality_profile":
            return invocation.quality_profile
        if source == "condition_json":
            return _canonical_json(conditions).decode("utf-8")
        if source.startswith("condition."):
            key = source.removeprefix("condition.")
            if key not in conditions:
                raise GatewayError(
                    "invalid_condition_manifest", f"The pinned workflow requires condition field '{key}'."
                )
            value = conditions[key]
            return _canonical_json(value).decode("utf-8") if isinstance(value, (dict, list)) else value
        raise RuntimeError(f"unhandled binding source {source}")

    def _build_workflow(
        self,
        *,
        source_mesh_filename: str,
        condition_manifest_filename: str,
        invocation: _Invocation,
        conditions: dict[str, Any],
        condition_images: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        workflow = copy.deepcopy(self.config.workflow_template)
        for binding in self.config.bindings:
            node = workflow[binding.node_id]
            inputs = node["inputs"]
            inputs[binding.input_name] = self._value_for_binding(
                binding.source,
                source_mesh_filename=source_mesh_filename,
                condition_manifest_filename=condition_manifest_filename,
                invocation=invocation,
                conditions=conditions,
                condition_images=condition_images or {},
            )
        return workflow

    async def _read_condition_images(self, uploads: list[UploadFile]) -> dict[str, bytes]:
        images: dict[str, bytes] = {}
        for upload in uploads:
            view = Path(upload.filename or "").stem.casefold()
            if view not in _CONDITION_VIEW_NAMES:
                raise GatewayError(
                    "invalid_condition_image",
                    f"Condition image filename must be one of the canonical views: {', '.join(_CONDITION_VIEW_NAMES)}.",
                )
            if view in images:
                raise GatewayError("invalid_condition_image", f"Condition image '{view}' was supplied twice.")
            content = await self._read_upload(
                upload, self.config.max_condition_bytes, f"condition image '{view}'"
            )
            if not content.startswith(b"\x89PNG\r\n\x1a\n"):
                raise GatewayError("invalid_condition_image", f"Condition image '{view}' is not a PNG file.")
            images[view] = content
        if images:
            if not self.config.condition_image_views:
                raise GatewayError(
                    "invalid_condition_image",
                    "This gateway workflow has no condition_image bindings; do not upload view renders.",
                )
            missing = [view for view in self.config.condition_image_views if view not in images]
            if missing:
                raise GatewayError(
                    "invalid_condition_image",
                    "The pinned workflow requires these condition views: " + ", ".join(missing) + ".",
                )
        return images

    async def submit(
        self,
        *,
        source_upload: UploadFile,
        condition_upload: UploadFile,
        invocation_text: str,
        workflow_manifest: str,
        idempotency_key: str,
        condition_image_uploads: list[UploadFile] | None = None,
    ) -> JobRecord:
        if not _IDEMPOTENCY_KEY.fullmatch(idempotency_key):
            raise GatewayError(
                "invalid_idempotency_key",
                "Idempotency-Key must contain 1-256 URL-safe identifier characters.",
            )
        if workflow_manifest != self.config.workflow_manifest:
            raise GatewayError(
                "workflow_manifest_mismatch",
                "The requested workflow manifest is not installed in this gateway.",
                status_code=409,
            )
        if self.config.require_source_mesh_binding and not self._has_source_mesh_binding:
            raise GatewayError(
                "workflow_not_mesh_conditioned",
                "The configured ComfyUI workflow has no source_mesh binding. A mesh-to-image or mesh-conditioned stage must be pinned before it can process Cube selections.",
                status_code=422,
            )

        source_mesh = await self._read_upload(source_upload, self.config.max_upload_bytes, "source_mesh")
        _basic_glb_check(source_mesh, label="source_mesh")
        condition_manifest = await self._read_upload(
            condition_upload, self.config.max_condition_bytes, "condition_manifest"
        )
        conditions = self._parse_conditions(condition_manifest)
        invocation = self._parse_invocation(invocation_text)
        client_images = await self._read_condition_images(condition_image_uploads or [])
        if self.config.condition_image_views and not client_images and self.config.conditioner is None:
            raise GatewayError(
                "conditioning_required",
                "The pinned workflow requires condition view renders and no server-side conditioner is configured. Upload the required condition images with the job.",
            )
        request_digest = self._request_digest(
            source_mesh, condition_manifest, invocation, workflow_manifest, client_images
        )
        existing = self.store.get_for_idempotency_key(idempotency_key)
        if existing is not None:
            if existing.request_digest != request_digest:
                raise GatewayError(
                    "idempotency_key_reused",
                    "Idempotency-Key was already used for a different immutable request.",
                    status_code=409,
                )
            return existing

        gateway_job_id = str(uuid.uuid4())
        try:
            record = self.store.create(gateway_job_id, idempotency_key, request_digest)
        except sqlite3.IntegrityError:
            # A concurrent duplicate arrives between the lookup and insert.
            existing = self.store.get_for_idempotency_key(idempotency_key)
            if existing is None:
                raise
            if existing.request_digest != request_digest:
                raise GatewayError(
                    "idempotency_key_reused",
                    "Idempotency-Key was already used for a different immutable request.",
                    status_code=409,
                )
            return existing

        try:
            source_filename, condition_filename = self._stage_inputs(
                gateway_job_id, source_mesh, condition_manifest
            )
            if client_images:
                # Preferred lane: the caller (e.g. the Cube editor) rendered the
                # selection views itself; bind them directly with no server render.
                staged_images = self._stage_condition_images(gateway_job_id, client_images)
                workflow = self._build_workflow(
                    source_mesh_filename=source_filename,
                    condition_manifest_filename=condition_filename,
                    invocation=invocation,
                    conditions=conditions,
                    condition_images=staged_images,
                )
                prompt_id = await self.comfy.enqueue(workflow, gateway_job_id)
                record = self.store.set_prompt_id(gateway_job_id, prompt_id)
            elif self._needs_conditioning:
                # Fallback lane: render the staged source mesh server-side. The
                # poll-driven refresh enqueues once the verified package is ready.
                pending_state = {
                    "invocation": invocation.model_dump(mode="json"),
                    "conditions": conditions,
                    "source_filename": source_filename,
                    "condition_filename": condition_filename,
                }
                self._pending_path(gateway_job_id).write_text(
                    json.dumps(pending_state), encoding="utf-8"
                )
                self._start_conditioning(gateway_job_id)
            else:
                workflow = self._build_workflow(
                    source_mesh_filename=source_filename,
                    condition_manifest_filename=condition_filename,
                    invocation=invocation,
                    conditions=conditions,
                )
                prompt_id = await self.comfy.enqueue(workflow, gateway_job_id)
                record = self.store.set_prompt_id(gateway_job_id, prompt_id)
        except GatewayError as exc:
            self.store.set_failed(gateway_job_id, exc.code, exc.message)
            raise
        except Exception as exc:  # pragma: no cover - defensive persistence guard
            self.store.set_failed(gateway_job_id, "gateway_submission_failed", "Gateway submission failed.")
            raise GatewayError(
                "gateway_submission_failed", "Gateway could not stage or submit the pinned workflow.", status_code=500
            ) from exc
        return record

    def _start_conditioning(self, job_id: str) -> None:
        """Start (or restart after a crash) the conditioning thread exactly once."""

        source_path = (self.config.comfy_input_dir / Path(_relative_input_path(job_id, "source.glb"))).resolve()
        with self._conditioning_lock:
            if job_id in self._conditioning_processes:
                return
            self._conditioning_processes[job_id] = None  # placeholder until Popen exists
        thread = threading.Thread(
            target=self._conditioning_worker, args=(job_id, source_path), daemon=True
        )
        thread.start()

    def _output_reference(self, history_entry: dict[str, Any]) -> tuple[str, str]:
        outputs = history_entry.get("outputs")
        if not isinstance(outputs, dict):
            raise GatewayError("comfy_protocol_error", "ComfyUI history has no output map.", status_code=502)
        output_node = outputs.get(self.config.output_node_id)
        if not isinstance(output_node, dict):
            raise GatewayError(
                "comfy_protocol_error", "ComfyUI history did not contain the configured mesh output node.", status_code=502
            )
        value = output_node.get(self.config.output_key)
        entries = value if isinstance(value, list) else [value]
        if not entries or entries[0] is None:
            raise GatewayError(
                "comfy_protocol_error", "ComfyUI mesh output node did not return a GLB artifact.", status_code=502
            )
        return _safe_output_reference(entries[0])

    @staticmethod
    def _history_failure(history_entry: dict[str, Any]) -> str | None:
        status = history_entry.get("status")
        if not isinstance(status, dict):
            return "ComfyUI history entry has no status object."
        state = status.get("status_str")
        completed = status.get("completed")
        if state == "success" and completed is True:
            return None
        if state in {"error", "failed", "cancelled"} or completed is True:
            messages = status.get("messages")
            if isinstance(messages, list):
                for message in reversed(messages):
                    if isinstance(message, (list, tuple)) and message:
                        return _safe_text(str(message[-1]), "ComfyUI workflow failed.")
            return "ComfyUI workflow did not complete successfully."
        return ""

    def _write_result(self, job_id: str, glb: bytes) -> tuple[str, str, int]:
        _basic_glb_check(glb, label="ComfyUI output")
        if self.config.output_scale is not None:
            glb = _scale_glb_positions(glb, self.config.output_scale)
        filename = f"{job_id}.glb"
        destination = (self.config.data_dir / "results" / filename).resolve()
        results_dir = (self.config.data_dir / "results").resolve()
        if results_dir not in destination.parents:
            raise RuntimeError("gateway result path escaped its data directory")
        temporary = destination.with_suffix(".glb.tmp")
        temporary.write_bytes(glb)
        os.replace(temporary, destination)
        return filename, hashlib.sha256(glb).hexdigest(), len(glb)

    async def _advance_pending_conditioning(self, record: JobRecord) -> JobRecord:
        """Enqueue a server-conditioned job once its verified renders exist."""

        conditions_dir = self._conditions_dir(record.job_id)
        error_path = conditions_dir / "error.json"
        ready_path = conditions_dir / "ready.json"
        if error_path.is_file():
            try:
                reason = json.loads(error_path.read_text(encoding="utf-8")).get("error", "")
            except (OSError, json.JSONDecodeError):
                reason = ""
            failed = self.store.set_failed_if_active(
                record.job_id, "conditioning_failed", reason or "Mesh conditioning failed."
            )
            return failed if failed is not None else record
        if not ready_path.is_file():
            # Still rendering, or the gateway restarted mid-render: restart the
            # worker if no thread owns this job any more.
            self._start_conditioning(record.job_id)
            return record
        pending_path = self._pending_path(record.job_id)
        try:
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            pending = json.loads(pending_path.read_text(encoding="utf-8"))
            staged_images = dict(ready["images"])
            invocation = _Invocation.model_validate(pending["invocation"])
            conditions = dict(pending["conditions"])
        except (OSError, KeyError, ValueError) as exc:
            failed = self.store.set_failed_if_active(
                record.job_id, "conditioning_failed", f"Conditioning state is unreadable: {exc}"
            )
            return failed if failed is not None else record
        if not self.store.try_claim_enqueue(record.job_id):
            refreshed = self.store.get(record.job_id)
            return refreshed if refreshed is not None else record
        try:
            workflow = self._build_workflow(
                source_mesh_filename=str(pending["source_filename"]),
                condition_manifest_filename=str(pending["condition_filename"]),
                invocation=invocation,
                conditions=conditions,
                condition_images=staged_images,
            )
            prompt_id = await self.comfy.enqueue(workflow, record.job_id)
        except GatewayError as exc:
            if exc.transient:
                self.store.release_enqueue_claim(record.job_id)
                raise
            failed = self.store.set_failed_if_active(record.job_id, exc.code, exc.message)
            return failed if failed is not None else record
        return self.store.set_prompt_id(record.job_id, prompt_id)

    async def _refresh(self, record: JobRecord) -> JobRecord:
        if record.status in {"succeeded", "failed", "cancelled"}:
            return record
        if record.comfy_prompt_id == _ENQUEUE_CLAIM:
            return record
        if record.comfy_prompt_id is None:
            if self._needs_conditioning and self._pending_path(record.job_id).is_file():
                return await self._advance_pending_conditioning(record)
            return record
        try:
            history_entry = await self.comfy.history(record.comfy_prompt_id)
            if history_entry is None:
                queue_state = await self.comfy.queue_state(record.comfy_prompt_id)
                if queue_state == "running" and record.status != "running":
                    return self.store.set_running(record.job_id)
                return record
            failure = self._history_failure(history_entry)
            if failure == "":
                if record.status != "running":
                    return self.store.set_running(record.job_id)
                return record
            if failure is not None:
                return self.store.set_failed(record.job_id, "comfy_workflow_failed", failure)
            filename, subfolder = self._output_reference(history_entry)
            glb = await self.comfy.fetch_output(filename, subfolder)
            result_filename, sha256, size = self._write_result(record.job_id, glb)
            return self.store.set_succeeded(record.job_id, result_filename, sha256, size)
        except GatewayError as exc:
            if exc.transient:
                raise
            return self.store.set_failed(record.job_id, exc.code, exc.message)

    def _status_payload(self, record: JobRecord) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "gateway_api": COMFY_GATEWAY_API,
            "job_id": record.job_id,
            "status": record.status,
        }
        if record.message:
            payload["message"] = record.message
        if record.status == "failed":
            payload["error"] = {
                "code": record.error_code or "comfy_gateway_failed",
                "message": record.message or "ComfyUI gateway job failed.",
            }
        if record.status == "succeeded":
            if not record.result_filename or not record.result_sha256 or record.result_size is None:
                # A corrupt local state must never become a malformed success response.
                raise GatewayError("gateway_result_missing", "Gateway result metadata is incomplete.", status_code=500)
            result_path = (self.config.data_dir / "results" / record.result_filename).resolve()
            results_dir = (self.config.data_dir / "results").resolve()
            if results_dir not in result_path.parents or not result_path.is_file():
                raise GatewayError("gateway_result_missing", "Gateway result data is unavailable.", status_code=500)
            glb = result_path.read_bytes()
            if len(glb) != record.result_size or hashlib.sha256(glb).hexdigest() != record.result_sha256:
                raise GatewayError("gateway_result_invalid", "Gateway result data no longer matches its record.", status_code=500)
            if len(glb) > self.config.max_result_bytes:
                raise GatewayError("gateway_result_invalid", "Gateway result exceeds its configured limit.", status_code=500)
            payload["result"] = {
                "provider_result_api": PROVIDER_RESULT_API,
                "mesh_glb_base64": base64.b64encode(glb).decode("ascii"),
                "adherence_mode": self.config.result_adherence_mode,
                "model_version": self.config.result_model_version,
                "timings_ms": {"gateway_total": max(0, record.updated_ms - record.created_ms)},
                "warnings": [],
                "metadata": {
                    "gateway_api": COMFY_GATEWAY_API,
                    "workflow_manifest": self.config.workflow_manifest,
                    "workflow_sha256": self.config.workflow_sha256,
                    "result_sha256": record.result_sha256,
                    **(
                        {"output_scale": self.config.output_scale}
                        if self.config.output_scale is not None
                        else {}
                    ),
                    **(
                        {"condition_views": list(self.config.condition_image_views)}
                        if self.config.condition_image_views
                        else {}
                    ),
                },
            }
        return payload

    async def status(self, job_id: str) -> dict[str, Any]:
        record = self.store.get(job_id)
        if record is None:
            raise GatewayError("job_not_found", "Gateway job was not found.", status_code=404)
        record = await self._refresh(record)
        return self._status_payload(record)

    async def release_gpu(self) -> dict[str, Any]:
        """Unload ComfyUI's warm models so another local worker can admit a job.

        The gateway owns the raw ComfyUI endpoints, so this is the only place a
        MeshDetail-side caller may request a model unload.  It refuses while any
        gateway job is queued or running: an active workflow must never lose its
        models mid-flight just because another provider wants the card.
        """

        if self.store.has_active_jobs():
            raise GatewayError(
                "gpu_busy",
                "A gateway job is queued or running; ComfyUI models will not be unloaded.",
                status_code=409,
            )
        await self.comfy.free()
        return {"gateway_api": COMFY_GATEWAY_API, "released": True}

    async def cancel(self, job_id: str, reason: str) -> tuple[dict[str, Any], bool]:
        record = self.store.get(job_id)
        if record is None:
            raise GatewayError("job_not_found", "Gateway job was not found.", status_code=404)
        if record.status in {"succeeded", "failed", "cancelled"}:
            return self._status_payload(record), True
        forwarded = True
        message = "Cancellation was forwarded to ComfyUI."
        if record.comfy_prompt_id and record.comfy_prompt_id != _ENQUEUE_CLAIM:
            try:
                await self.comfy.cancel(record.comfy_prompt_id)
            except GatewayError:
                # The local orchestration cancellation must be durable even if
                # ComfyUI crashed.  The caller gets a clear forwarding marker.
                forwarded = False
                message = "Cancellation was recorded locally; ComfyUI could not be reached."
        else:
            # The job is still in (or before) its conditioning stage; stop the
            # local render process rather than contacting ComfyUI.
            self._cancel_conditioning(job_id)
            message = "Cancellation stopped the job before ComfyUI submission."
        record = self.store.set_cancelled(record.job_id, message)
        return self._status_payload(record), forwarded


def create_app(
    config: GatewayConfig,
    *,
    comfy_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create a testable FastAPI gateway; production entrypoint binds loopback."""

    service = GatewayService(config, comfy_transport=comfy_transport)
    app = FastAPI(title="Comfy Detail Gateway", version="1.0.0")
    app.state.gateway_service = service

    @app.exception_handler(GatewayError)
    async def gateway_error_handler(_request: object, error: GatewayError) -> JSONResponse:
        return _error_response(error)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"gateway_api": COMFY_GATEWAY_API, "status": "ok"}

    @app.post("/v1/jobs")
    async def submit_job(
        source_mesh: UploadFile = File(...),
        condition_manifest: UploadFile = File(...),
        invocation: str = Form(...),
        workflow_manifest: str = Form(...),
        condition_images: list[UploadFile] = File(default=[]),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        provider_api: str | None = Header(default=None, alias="X-Meshdetail-Provider-API"),
    ) -> dict[str, Any]:
        if idempotency_key is None:
            raise GatewayError("idempotency_key_required", "Idempotency-Key header is required.", status_code=400)
        if provider_api is not None and provider_api != "detail-provider/v1":
            raise GatewayError("provider_api_mismatch", "Unsupported MeshDetail provider API version.")
        record = await service.submit(
            source_upload=source_mesh,
            condition_upload=condition_manifest,
            invocation_text=invocation,
            workflow_manifest=workflow_manifest,
            idempotency_key=idempotency_key,
            condition_image_uploads=condition_images,
        )
        if record.status not in {"queued", "running"}:
            # A duplicate request for a previously failed/cancelled key is not a
            # new submission. Return a useful protocol error rather than a shape
            # the upstream provider would mistake for an active submission.
            raise GatewayError(
                "idempotency_job_terminal",
                "Idempotency-Key refers to a terminal gateway job; use a new local job id to retry.",
                status_code=409,
            )
        return {
            "gateway_api": COMFY_GATEWAY_API,
            "job_id": record.job_id,
            "status": record.status,
        }

    @app.get("/v1/jobs/{job_id}")
    async def job_status(job_id: str) -> dict[str, Any]:
        return await service.status(job_id)

    @app.post("/v1/maintenance/release-gpu")
    async def release_gpu() -> dict[str, Any]:
        return await service.release_gpu()

    @app.post("/v1/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str, payload: _CancelRequest | None = None) -> dict[str, Any]:
        response, forwarded = await service.cancel(
            job_id, (payload.reason if payload is not None else "cancelled_by_local_service")
        )
        return {"accepted": True, "cancel_forwarded": forwarded, **response}

    return app
