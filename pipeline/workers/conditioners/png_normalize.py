"""Remove volatile Blender PNG metadata while preserving rendered pixel bytes.

Blender includes render date/time and render-duration ``tEXt`` chunks in every PNG.  Those
fields make identical pixels hash differently across otherwise identical headless runs.
The conditioner owns its PNGs, so it strips only known volatile metadata before recording
the artifact SHA-256 in its manifest.
"""

from __future__ import annotations

import os
import struct
import zlib
from pathlib import Path


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
VOLATILE_CHUNK_TYPES = frozenset({b"tEXt", b"zTXt", b"iTXt", b"tIME", b"eXIf", b"oFFs"})


class PngNormalizationError(ValueError):
    """Raised when a supposed rendered PNG is malformed or unsafe to rewrite."""


def _chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def normalize_png_bytes(payload: bytes) -> bytes:
    """Return a valid PNG without Blender's variable metadata chunks.

    Pixel/IDAT data and all other PNG chunks retain their original order and bytes.  CRCs
    are validated and re-emitted, so a corrupt or truncated render cannot be silently
    recorded as a valid condition image.
    """

    if not payload.startswith(PNG_SIGNATURE):
        raise PngNormalizationError("rendered image does not start with a PNG signature")
    cursor = len(PNG_SIGNATURE)
    chunks: list[tuple[bytes, bytes]] = []
    saw_ihdr = False
    saw_idat = False
    saw_iend = False

    while cursor < len(payload):
        if cursor + 12 > len(payload):
            raise PngNormalizationError("truncated PNG chunk header")
        length = struct.unpack(">I", payload[cursor : cursor + 4])[0]
        chunk_type = payload[cursor + 4 : cursor + 8]
        start = cursor + 8
        end = start + length
        crc_end = end + 4
        if crc_end > len(payload):
            raise PngNormalizationError("truncated PNG chunk data")
        data = payload[start:end]
        expected_crc = struct.unpack(">I", payload[end:crc_end])[0]
        actual_crc = zlib.crc32(chunk_type)
        actual_crc = zlib.crc32(data, actual_crc) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise PngNormalizationError(f"PNG CRC mismatch in {chunk_type.decode('latin-1')!r} chunk")
        cursor = crc_end

        if not saw_ihdr:
            if chunk_type != b"IHDR" or length != 13:
                raise PngNormalizationError("PNG must begin with a 13-byte IHDR chunk")
            saw_ihdr = True
        if chunk_type == b"IDAT":
            saw_idat = True
        if chunk_type == b"IEND":
            if length != 0:
                raise PngNormalizationError("IEND chunk must be empty")
            if cursor != len(payload):
                raise PngNormalizationError("PNG has data after IEND")
            saw_iend = True

        if chunk_type not in VOLATILE_CHUNK_TYPES:
            chunks.append((chunk_type, data))
        if saw_iend:
            break

    if not saw_ihdr or not saw_idat or not saw_iend:
        raise PngNormalizationError("PNG is missing IHDR, IDAT, or IEND")
    return PNG_SIGNATURE + b"".join(_chunk(chunk_type, data) for chunk_type, data in chunks)


def normalize_png_file(path: Path) -> None:
    """Atomically replace ``path`` with its metadata-normalized PNG form."""

    image_path = Path(path)
    normalized = normalize_png_bytes(image_path.read_bytes())
    temporary = image_path.with_name(image_path.name + ".normalize-tmp")
    try:
        temporary.write_bytes(normalized)
        os.replace(temporary, image_path)
    finally:
        if temporary.exists():
            temporary.unlink()

