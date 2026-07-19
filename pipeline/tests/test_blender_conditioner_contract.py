from __future__ import annotations

import hashlib
import struct
import sys
import zlib
from pathlib import Path

import pytest


CONDITIONER_DIR = Path(__file__).resolve().parents[1] / "workers" / "conditioners"
sys.path.insert(0, str(CONDITIONER_DIR))

from manifest_contract import (  # noqa: E402
    CANONICAL_VIEW_NAMES,
    CONDITION_MANIFEST_SCHEMA,
    CONDITIONER_ID,
    ConditionManifestError,
    validate_condition_manifest,
    verify_condition_package,
)
from png_normalize import PNG_SIGNATURE, normalize_png_bytes  # noqa: E402


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _manifest() -> dict:
    image = b"not a real png, but hash verification is format-agnostic"
    return {
        "schema": CONDITION_MANIFEST_SCHEMA,
        "conditioner": {
            "id": CONDITIONER_ID,
            "version": "1.0.0",
            "blender_version": "5.2.0 LTS",
        },
        "source": {
            "filename": "selection.glb",
            "sha256": _digest(b"source"),
            "bytes": 6,
        },
        "coordinate_frame": {
            "handedness": "right_handed",
            "working_up_axis": "+Z",
            "description": "Blender coordinates after glTF import.",
        },
        "framing": {
            "projection": "orthographic",
            "center": [0.0, 0.0, 0.0],
            "largest_extent": 1.0,
            "ortho_scale": 1.25,
            "margin": 1.25,
            "axis_aligned_bounds": {
                "minimum": [-0.5, -0.5, -0.5],
                "maximum": [0.5, 0.5, 0.5],
            },
        },
        "render": {"engine": "BLENDER_EEVEE", "resolution": [256, 256]},
        "views": [
            {
                "name": name,
                "filename": f"{name}.png",
                "sha256": _digest(image),
                "bytes": len(image),
                "camera_position": [0.0, 0.0, 3.0],
                "camera_target": [0.0, 0.0, 0.0],
                "view_direction": [0.0, 0.0, -1.0],
            }
            for name in CANONICAL_VIEW_NAMES
        ],
    }


def test_condition_manifest_contract_and_file_hashes(tmp_path: Path) -> None:
    manifest = _manifest()
    for view in manifest["views"]:
        (tmp_path / view["filename"]).write_bytes(b"not a real png, but hash verification is format-agnostic")

    validate_condition_manifest(manifest)
    verify_condition_package(manifest, tmp_path)


def test_condition_manifest_requires_canonical_view_order() -> None:
    manifest = _manifest()
    manifest["views"][0]["name"] = "rear"
    with pytest.raises(ConditionManifestError, match="canonical ordered names"):
        validate_condition_manifest(manifest)


def test_condition_manifest_rejects_nested_image_paths() -> None:
    manifest = _manifest()
    manifest["views"][0]["filename"] = "nested/front.png"
    with pytest.raises(ConditionManifestError, match="without a path"):
        validate_condition_manifest(manifest)


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)


def test_png_normalization_strips_volatile_blender_text_without_changing_idat() -> None:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x10\x20\x30")
    rendered_once = (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"tEXt", b"Date\x002026/07/18 20:47:08")
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    rendered_again = (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"tEXt", b"Date\x002026/07/18 20:49:08")
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )

    normalized_once = normalize_png_bytes(rendered_once)
    normalized_again = normalize_png_bytes(rendered_again)
    assert normalized_once == normalized_again
    assert b"Date\x00" not in normalized_once
