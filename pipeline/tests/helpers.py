from __future__ import annotations

import json
import struct


def minimal_triangle_glb(
    minimum: tuple[float, float, float] = (-0.5, -0.5, -0.5),
    maximum: tuple[float, float, float] = (0.5, 0.5, 0.5),
    position_count: int = 3,
    node_translation: tuple[float, float, float] | None = None,
    declared_buffer_length: int | None = None,
) -> bytes:
    """Create a tiny valid-enough GLB fixture with POSITION accessor bounds."""

    if position_count < 3:
        raise ValueError("position_count must describe at least one triangle")
    binary_length = position_count * 12
    buffer_length = binary_length if declared_buffer_length is None else declared_buffer_length

    node = {"mesh": 0}
    if node_translation is not None:
        node["translation"] = list(node_translation)
    document = {
        "asset": {"version": "2.0", "generator": "ai-detail-pipeline tests"},
        "buffers": [{"byteLength": buffer_length}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": binary_length}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": position_count,
                "type": "VEC3",
                "min": list(minimum),
                "max": list(maximum),
            }
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [node],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    binary_chunk = b"\x00" * binary_length
    binary_chunk += b"\x00" * ((-len(binary_chunk)) % 4)
    body = (
        struct.pack("<II", len(json_chunk), 0x4E4F534A)
        + json_chunk
        + struct.pack("<II", len(binary_chunk), 0x004E4942)
        + binary_chunk
    )
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def minimal_png(payload: bytes = b"view") -> bytes:
    """A PNG-signature-prefixed fixture; the service validates only the magic bytes."""

    return b"\x89PNG\r\n\x1a\n" + payload


def empty_glb() -> bytes:
    document = {"asset": {"version": "2.0"}}
    json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk += b" " * ((-len(json_chunk)) % 4)
    body = struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body
