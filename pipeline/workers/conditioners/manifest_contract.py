"""Portable contract helpers for Blender multi-view condition packages.

This module intentionally depends only on the Python standard library.  Blender uses it
while writing a package and ordinary Python tests/useful tooling can validate a completed
package without loading Blender.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


CONDITION_MANIFEST_SCHEMA = "ai-detail-pipeline/condition-manifest/v1"
CONDITIONER_ID = "blender-multiview-conditioner"
CANONICAL_VIEW_NAMES = ("front", "rear", "left", "right", "top", "bottom")

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ConditionManifestError(ValueError):
    """Raised when a condition package does not meet the portable contract."""


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a lowercase SHA-256 digest without loading the whole artifact in memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConditionManifestError(f"{path} must be an object")
    return value


def _require_string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConditionManifestError(f"{path} must be a non-empty string")
    return value


def _require_sha256(value: Any, path: str) -> str:
    digest = _require_string(value, path)
    if not _SHA256_RE.fullmatch(digest):
        raise ConditionManifestError(f"{path} must be a lowercase SHA-256 digest")
    return digest


def _require_nonnegative_int(value: Any, path: str, *, positive: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ConditionManifestError(f"{path} must be a non-negative integer")
    if positive and value == 0:
        raise ConditionManifestError(f"{path} must be greater than zero")
    return value


def _require_positive_number(value: Any, path: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
        raise ConditionManifestError(f"{path} must be a positive number")
    return float(value)


def _require_vec3(value: Any, path: str) -> None:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 3
        or any(not isinstance(component, (int, float)) or isinstance(component, bool) for component in value)
    ):
        raise ConditionManifestError(f"{path} must be a three-number vector")


def validate_condition_manifest(manifest: Mapping[str, Any]) -> None:
    """Validate the fields needed to safely consume a six-view condition package.

    This validates the manifest's structure and claims.  Use
    :func:`verify_condition_package` to additionally verify files and hashes.
    """

    root = _require_mapping(manifest, "manifest")
    if root.get("schema") != CONDITION_MANIFEST_SCHEMA:
        raise ConditionManifestError(f"schema must be {CONDITION_MANIFEST_SCHEMA!r}")

    conditioner = _require_mapping(root.get("conditioner"), "conditioner")
    if conditioner.get("id") != CONDITIONER_ID:
        raise ConditionManifestError(f"conditioner.id must be {CONDITIONER_ID!r}")
    _require_string(conditioner.get("version"), "conditioner.version")
    _require_string(conditioner.get("blender_version"), "conditioner.blender_version")

    source = _require_mapping(root.get("source"), "source")
    _require_string(source.get("filename"), "source.filename")
    _require_sha256(source.get("sha256"), "source.sha256")
    _require_nonnegative_int(source.get("bytes"), "source.bytes", positive=True)

    coordinate_frame = _require_mapping(root.get("coordinate_frame"), "coordinate_frame")
    if coordinate_frame.get("working_up_axis") != "+Z":
        raise ConditionManifestError("coordinate_frame.working_up_axis must be '+Z'")
    if coordinate_frame.get("handedness") != "right_handed":
        raise ConditionManifestError("coordinate_frame.handedness must be 'right_handed'")
    _require_string(coordinate_frame.get("description"), "coordinate_frame.description")

    framing = _require_mapping(root.get("framing"), "framing")
    if framing.get("projection") != "orthographic":
        raise ConditionManifestError("framing.projection must be 'orthographic'")
    _require_vec3(framing.get("center"), "framing.center")
    _require_positive_number(framing.get("largest_extent"), "framing.largest_extent")
    _require_positive_number(framing.get("ortho_scale"), "framing.ortho_scale")
    _require_positive_number(framing.get("margin"), "framing.margin")
    bounds = _require_mapping(framing.get("axis_aligned_bounds"), "framing.axis_aligned_bounds")
    _require_vec3(bounds.get("minimum"), "framing.axis_aligned_bounds.minimum")
    _require_vec3(bounds.get("maximum"), "framing.axis_aligned_bounds.maximum")

    render = _require_mapping(root.get("render"), "render")
    if render.get("engine") != "BLENDER_EEVEE":
        raise ConditionManifestError("render.engine must be 'BLENDER_EEVEE'")
    resolution = render.get("resolution")
    if (
        not isinstance(resolution, Sequence)
        or isinstance(resolution, (str, bytes))
        or len(resolution) != 2
    ):
        raise ConditionManifestError("render.resolution must be a two-integer vector")
    _require_nonnegative_int(resolution[0], "render.resolution[0]", positive=True)
    _require_nonnegative_int(resolution[1], "render.resolution[1]", positive=True)

    views = root.get("views")
    if not isinstance(views, Sequence) or isinstance(views, (str, bytes)):
        raise ConditionManifestError("views must be an ordered array")
    names = []
    for index, view_value in enumerate(views):
        view = _require_mapping(view_value, f"views[{index}]")
        names.append(view.get("name"))
        _require_string(view.get("filename"), f"views[{index}].filename")
        filename = view["filename"]
        if Path(filename).name != filename or not filename.lower().endswith(".png"):
            raise ConditionManifestError(f"views[{index}].filename must be a PNG filename without a path")
        _require_sha256(view.get("sha256"), f"views[{index}].sha256")
        _require_nonnegative_int(view.get("bytes"), f"views[{index}].bytes", positive=True)
        _require_vec3(view.get("camera_position"), f"views[{index}].camera_position")
        _require_vec3(view.get("camera_target"), f"views[{index}].camera_target")
        _require_vec3(view.get("view_direction"), f"views[{index}].view_direction")

    if tuple(names) != CANONICAL_VIEW_NAMES:
        raise ConditionManifestError(
            "views must use the canonical ordered names " + ", ".join(CANONICAL_VIEW_NAMES)
        )


def verify_condition_package(manifest: Mapping[str, Any], output_dir: Path) -> None:
    """Validate a manifest and prove that its source and six PNG hashes are present."""

    validate_condition_manifest(manifest)
    directory = Path(output_dir)
    for view in manifest["views"]:
        image_path = directory / view["filename"]
        if not image_path.is_file():
            raise ConditionManifestError(f"missing condition image: {image_path}")
        actual_bytes = image_path.stat().st_size
        if actual_bytes != view["bytes"]:
            raise ConditionManifestError(
                f"byte count mismatch for {image_path.name}: expected {view['bytes']}, got {actual_bytes}"
            )
        actual_digest = sha256_file(image_path)
        if actual_digest != view["sha256"]:
            raise ConditionManifestError(f"SHA-256 mismatch for {image_path.name}")
