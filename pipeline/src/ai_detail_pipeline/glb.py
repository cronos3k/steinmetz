"""Small, dependency-free GLB validation and bounds extraction.

This deliberately does not rewrite geometry. Full canonicalization/retopology belongs
in a dedicated mesh-processing provider where its dependencies can be isolated.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from typing import Any

from .contracts import Bounds, GlbValidation


class GlbError(ValueError):
    pass


_MAGIC = b"glTF"
_JSON_CHUNK = 0x4E4F534A
_BINARY_CHUNK = 0x004E4942
_COMPONENT_SIZES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
_TYPE_COMPONENTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


@dataclass(frozen=True, slots=True)
class ParsedGlb:
    version: int
    declared_length: int
    document: dict[str, Any]
    binary_chunk_length: int | None


def parse_glb(data: bytes) -> ParsedGlb:
    if len(data) < 20:
        raise GlbError("file is shorter than a GLB header and JSON chunk header")
    magic, version, declared_length = struct.unpack_from("<4sII", data, 0)
    if magic != _MAGIC:
        raise GlbError("missing GLB magic header")
    if version != 2:
        raise GlbError(f"unsupported GLB version {version}; expected 2")
    if declared_length != len(data):
        raise GlbError(f"GLB declared length {declared_length} does not match {len(data)} bytes")

    offset = 12
    json_document: dict[str, Any] | None = None
    binary_chunk_length: int | None = None
    chunk_index = 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise GlbError("truncated GLB chunk header")
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if chunk_length % 4:
            raise GlbError("GLB chunk length must be aligned to four bytes")
        end = offset + chunk_length
        if end > len(data):
            raise GlbError("GLB chunk extends beyond the declared file length")
        if chunk_index == 0 and chunk_type != _JSON_CHUNK:
            raise GlbError("first GLB chunk must be JSON")
        if chunk_type == _JSON_CHUNK:
            if json_document is not None:
                raise GlbError("GLB contains more than one JSON chunk")
            try:
                decoded = data[offset:end].rstrip(b" \t\r\n\x00").decode("utf-8")
                parsed = json.loads(decoded)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise GlbError(f"invalid GLB JSON chunk: {exc}") from exc
            if not isinstance(parsed, dict):
                raise GlbError("GLB JSON root must be an object")
            json_document = parsed
        elif chunk_type == _BINARY_CHUNK:
            if binary_chunk_length is not None:
                raise GlbError("GLB contains more than one binary chunk")
            binary_chunk_length = chunk_length
        offset = end
        chunk_index += 1

    if offset != len(data) or json_document is None:
        raise GlbError("GLB has no usable JSON chunk")
    asset = json_document.get("asset")
    if not isinstance(asset, dict) or not str(asset.get("version", "")).startswith("2"):
        raise GlbError("GLB asset.version must declare glTF 2.x")
    return ParsedGlb(
        version=version,
        declared_length=declared_length,
        document=json_document,
        binary_chunk_length=binary_chunk_length,
    )


def _has_node_transforms(document: dict[str, Any]) -> bool:
    nodes = document.get("nodes")
    return isinstance(nodes, list) and any(
        isinstance(node, dict)
        and any(key in node for key in ("matrix", "translation", "rotation", "scale"))
        for node in nodes
    )


def _position_bounds(document: dict[str, Any]) -> tuple[Bounds | None, list[str]]:
    warnings: list[str] = []
    accessors = document.get("accessors")
    meshes = document.get("meshes")
    if not isinstance(accessors, list) or not isinstance(meshes, list):
        return None, ["GLB has no meshes/accessors from which to derive POSITION bounds"]

    minima: list[tuple[float, float, float]] = []
    maxima: list[tuple[float, float, float]] = []
    for mesh in meshes:
        if not isinstance(mesh, dict):
            continue
        primitives = mesh.get("primitives")
        if not isinstance(primitives, list):
            continue
        for primitive in primitives:
            if not isinstance(primitive, dict):
                continue
            attributes = primitive.get("attributes")
            if not isinstance(attributes, dict):
                continue
            accessor_index = attributes.get("POSITION")
            if not isinstance(accessor_index, int) or not (0 <= accessor_index < len(accessors)):
                warnings.append("a primitive has no valid POSITION accessor")
                continue
            accessor = accessors[accessor_index]
            if not isinstance(accessor, dict):
                continue
            minimum, maximum = accessor.get("min"), accessor.get("max")
            if (
                accessor.get("type") != "VEC3"
                or not isinstance(minimum, list)
                or not isinstance(maximum, list)
                or len(minimum) != 3
                or len(maximum) != 3
            ):
                warnings.append("a POSITION accessor lacks VEC3 min/max bounds")
                continue
            try:
                minima.append(tuple(float(value) for value in minimum))
                maxima.append(tuple(float(value) for value in maximum))
            except (TypeError, ValueError):
                warnings.append("a POSITION accessor has non-numeric bounds")

    if not minima:
        return None, warnings or ["no POSITION bounds found"]
    bounds = Bounds(
        minimum=tuple(min(values[index] for values in minima) for index in range(3)),
        maximum=tuple(max(values[index] for values in maxima) for index in range(3)),
    )
    if _has_node_transforms(document):
        warnings.append("POSITION bounds are mesh-local; node transforms have not been baked")
    return bounds, warnings


def _referenced_accessor_indices(document: dict[str, Any]) -> tuple[set[int], list[str]]:
    indices: set[int] = set()
    warnings: list[str] = []
    meshes = document.get("meshes")
    if not isinstance(meshes, list):
        return indices, ["GLB has no meshes"]
    for mesh in meshes:
        if not isinstance(mesh, dict):
            warnings.append("GLB has a non-object mesh")
            continue
        primitives = mesh.get("primitives")
        if not isinstance(primitives, list):
            warnings.append("a mesh has no primitive list")
            continue
        for primitive in primitives:
            if not isinstance(primitive, dict):
                warnings.append("a mesh has a non-object primitive")
                continue
            attributes = primitive.get("attributes")
            if not isinstance(attributes, dict):
                warnings.append("a primitive has no attribute map")
                continue
            for accessor_index in attributes.values():
                if isinstance(accessor_index, int):
                    indices.add(accessor_index)
                else:
                    warnings.append("a primitive attribute has a non-integer accessor index")
            if "indices" in primitive:
                accessor_index = primitive["indices"]
                if isinstance(accessor_index, int):
                    indices.add(accessor_index)
                else:
                    warnings.append("a primitive index accessor is not an integer")
    return indices, warnings


def _validate_referenced_accessor_layout(
    document: dict[str, Any], binary_chunk_length: int | None
) -> tuple[bool, list[str]]:
    """Check that primitive-referenced accessors fit inside the embedded GLB buffer."""

    warnings: list[str] = []
    buffers = document.get("buffers")
    views = document.get("bufferViews")
    accessors = document.get("accessors")
    if not isinstance(buffers, list) or len(buffers) != 1:
        return False, ["a self-contained mesh GLB must declare exactly one buffer"]
    if not isinstance(views, list) or not isinstance(accessors, list):
        return False, ["GLB has no bufferViews/accessors for mesh data"]
    buffer = buffers[0]
    if not isinstance(buffer, dict) or "uri" in buffer:
        return False, ["mesh GLB must use an embedded binary buffer"]
    declared_buffer_length = buffer.get("byteLength")
    if (
        not isinstance(declared_buffer_length, int)
        or declared_buffer_length < 0
        or binary_chunk_length is None
        or declared_buffer_length > binary_chunk_length
    ):
        return False, ["embedded buffer length is missing or exceeds the GLB binary chunk"]

    for view in views:
        if not isinstance(view, dict):
            warnings.append("a bufferView is not an object")
            continue
        buffer_index = view.get("buffer")
        offset = view.get("byteOffset", 0)
        length = view.get("byteLength")
        stride = view.get("byteStride")
        if (
            buffer_index != 0
            or not isinstance(offset, int)
            or offset < 0
            or not isinstance(length, int)
            or length < 0
            or offset + length > declared_buffer_length
        ):
            warnings.append("a bufferView exceeds the embedded buffer")
        if stride is not None and (not isinstance(stride, int) or stride <= 0):
            warnings.append("a bufferView has an invalid byteStride")

    referenced, reference_warnings = _referenced_accessor_indices(document)
    warnings.extend(reference_warnings)
    if not referenced:
        warnings.append("GLB has no primitive-referenced accessors")
    for accessor_index in referenced:
        if not (0 <= accessor_index < len(accessors)):
            warnings.append("a primitive references an accessor outside the accessor table")
            continue
        accessor = accessors[accessor_index]
        if not isinstance(accessor, dict):
            warnings.append("a primitive references a non-object accessor")
            continue
        view_index = accessor.get("bufferView")
        component_size = _COMPONENT_SIZES.get(accessor.get("componentType"))
        component_count = _TYPE_COMPONENTS.get(accessor.get("type"))
        count = accessor.get("count")
        accessor_offset = accessor.get("byteOffset", 0)
        if (
            not isinstance(view_index, int)
            or not (0 <= view_index < len(views))
            or component_size is None
            or component_count is None
            or not isinstance(count, int)
            or count < 0
            or not isinstance(accessor_offset, int)
            or accessor_offset < 0
        ):
            warnings.append("a primitive-referenced accessor has invalid layout metadata")
            continue
        view = views[view_index]
        if not isinstance(view, dict):
            warnings.append("a primitive-referenced accessor points to an invalid bufferView")
            continue
        view_length = view.get("byteLength")
        stride = view.get("byteStride", component_size * component_count)
        element_size = component_size * component_count
        if not isinstance(view_length, int) or not isinstance(stride, int) or stride < element_size:
            warnings.append("a primitive-referenced accessor has an invalid element stride")
            continue
        end = accessor_offset if count == 0 else accessor_offset + (count - 1) * stride + element_size
        if end > view_length:
            warnings.append("a primitive-referenced accessor exceeds its bufferView")

    return not warnings, warnings


def _triangle_count(document: dict[str, Any]) -> tuple[int | None, list[str]]:
    """Count triangle primitives from accessors without loading a mesh library.

    A ``None`` value means an accessor needed for a conservative total was absent or
    invalid. This is intentionally separate from structural GLB validity: a valid
    glTF can contain points/lines as well as triangles.
    """

    warnings: list[str] = []
    accessors = document.get("accessors")
    meshes = document.get("meshes")
    if not isinstance(accessors, list) or not isinstance(meshes, list):
        return None, ["GLB has no meshes/accessors from which to derive a triangle count"]

    total = 0
    saw_triangle_primitive = False
    incomplete = False
    for mesh in meshes:
        if not isinstance(mesh, dict):
            continue
        primitives = mesh.get("primitives")
        if not isinstance(primitives, list):
            continue
        for primitive in primitives:
            if not isinstance(primitive, dict):
                continue
            mode = primitive.get("mode", 4)
            if not isinstance(mode, int):
                warnings.append("a primitive has a non-integer topology mode")
                incomplete = True
                continue
            if mode not in {4, 5, 6}:
                continue
            saw_triangle_primitive = True
            if "indices" in primitive:
                accessor_index = primitive["indices"]
            else:
                attributes = primitive.get("attributes")
                accessor_index = attributes.get("POSITION") if isinstance(attributes, dict) else None
            if not isinstance(accessor_index, int) or not (0 <= accessor_index < len(accessors)):
                warnings.append("a triangle primitive has no valid index or POSITION accessor")
                incomplete = True
                continue
            accessor = accessors[accessor_index]
            count = accessor.get("count") if isinstance(accessor, dict) else None
            if not isinstance(count, int) or count < 0:
                warnings.append("a triangle primitive accessor has no valid count")
                incomplete = True
                continue
            if mode == 4:
                if count % 3:
                    warnings.append("a TRIANGLES primitive accessor count is not divisible by three")
                total += count // 3
            else:
                total += max(0, count - 2)

    if incomplete or not saw_triangle_primitive:
        return None, warnings
    return total, warnings


def validate_glb(data: bytes) -> GlbValidation:
    try:
        parsed = parse_glb(data)
    except GlbError as exc:
        return GlbValidation(valid=False, warnings=[str(exc)])
    bounds, warnings = _position_bounds(parsed.document)
    triangle_count, triangle_warnings = _triangle_count(parsed.document)
    layout_valid, layout_warnings = _validate_referenced_accessor_layout(
        parsed.document, parsed.binary_chunk_length
    )
    renderable = triangle_count is not None and triangle_count > 0
    if not renderable:
        triangle_warnings.append("GLB must contain at least one renderable triangle primitive")
    return GlbValidation(
        valid=layout_valid and renderable,
        glb_version=parsed.version,
        declared_length=parsed.declared_length,
        bounds=bounds,
        triangle_count=triangle_count,
        has_node_transforms=_has_node_transforms(parsed.document),
        warnings=[*warnings, *triangle_warnings, *layout_warnings],
    )


def is_within_envelope(source: Bounds | None, output: Bounds | None, padding: float) -> bool | None:
    """Return None when a conservative check cannot be made from supplied GLB metadata."""

    if source is None or output is None:
        return None
    for index, extent in enumerate(source.extent):
        margin = max(abs(extent), 1e-6) * padding
        if output.minimum[index] < source.minimum[index] - margin:
            return False
        if output.maximum[index] > source.maximum[index] + margin:
            return False
    return True


def is_within_unit_box(output: Bounds | None, padding: float) -> bool | None:
    """Validate output against the canonical centered unit selection volume."""

    if output is None:
        return None
    lower, upper = -0.5 - padding, 0.5 + padding
    return all(
        lower <= output.minimum[index] and output.maximum[index] <= upper for index in range(3)
    )
