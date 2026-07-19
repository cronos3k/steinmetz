"""Headless Blender 5.2 GLB -> deterministic canonical multi-view RGB conditioner.

Run this file through Blender, not the system Python::

    blender.exe --background --factory-startup --python blender_multiview_conditioner.py -- \
      --source source.glb --output job/conditions

It only imports the source GLB into Blender's temporary process.  It never saves or
rewrites that source file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from manifest_contract import (  # noqa: E402 - Blender needs the path adjustment above.
    CANONICAL_VIEW_NAMES,
    CONDITIONER_ID,
    CONDITION_MANIFEST_SCHEMA,
    sha256_file,
    validate_condition_manifest,
    verify_condition_package,
)
from png_normalize import normalize_png_file  # noqa: E402 - see SCRIPT_DIR adjustment above.


CONDITIONER_VERSION = "1.0.0"
DEFAULT_RESOLUTION = 512
DEFAULT_MARGIN = 1.25
DEFAULT_SAMPLES = 32
IMAGE_EXTENSION = ".png"
MANIFEST_FILENAME = "condition-manifest.json"
# Blender 5.2's public RNA enum calls the current Eevee implementation
# ``BLENDER_EEVEE`` (not the older ``BLENDER_EEVEE_NEXT`` identifier).
RENDER_ENGINE = "BLENDER_EEVEE"

# Names are intentionally defined in a fixed order.  Positions and directions are in
# Blender world coordinates after the glTF importer has converted the input convention.
VIEW_DIRECTIONS = {
    "front": Vector((0.0, 1.0, 0.0)),
    "rear": Vector((0.0, -1.0, 0.0)),
    "left": Vector((1.0, 0.0, 0.0)),
    "right": Vector((-1.0, 0.0, 0.0)),
    "top": Vector((0.0, 0.0, -1.0)),
    "bottom": Vector((0.0, 0.0, 1.0)),
}


def _blender_cli_arguments() -> list[str]:
    """Return only arguments after Blender's conventional ``--`` separator."""

    if "--" not in sys.argv:
        return []
    return sys.argv[sys.argv.index("--") + 1 :]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render deterministic six-view PNG conditions from a source GLB using Blender."
    )
    parser.add_argument("--source", required=True, help="Existing source .glb; it is read only.")
    parser.add_argument("--output", required=True, help="Empty/new job condition directory.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=DEFAULT_RESOLUTION,
        help=f"Square PNG resolution (default: {DEFAULT_RESOLUTION}).",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=DEFAULT_MARGIN,
        help=f"Orthographic framing multiplier > 1 (default: {DEFAULT_MARGIN}).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help=f"Eevee render samples (default: {DEFAULT_SAMPLES}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace only this conditioner's six PNGs and manifest in an otherwise empty output directory.",
    )
    arguments = parser.parse_args(argv)
    if arguments.resolution < 64:
        parser.error("--resolution must be at least 64")
    if not math.isfinite(arguments.margin) or arguments.margin <= 1.0:
        parser.error("--margin must be finite and greater than 1.0")
    if arguments.samples < 1:
        parser.error("--samples must be at least 1")
    return arguments


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _as_list(vector: Vector) -> list[float]:
    return [float(vector.x), float(vector.y), float(vector.z)]


def _prepare_output_directory(output_dir: Path, *, force: bool) -> None:
    """Create a safe job directory without deleting anything unrelated."""

    output_dir.mkdir(parents=True, exist_ok=True)
    generated_names = {MANIFEST_FILENAME, *(f"{name}{IMAGE_EXTENSION}" for name in CANONICAL_VIEW_NAMES)}
    entries = list(output_dir.iterdir())
    unknown_entries = [entry for entry in entries if entry.name not in generated_names]
    generated_entries = [entry for entry in entries if entry.name in generated_names]
    if unknown_entries:
        names = ", ".join(entry.name for entry in unknown_entries[:5])
        raise RuntimeError(
            f"output directory is not dedicated to this conditioner; refusing to touch: {names}"
        )
    if generated_entries and not force:
        raise RuntimeError(
            "output directory already contains a condition package; choose a new job directory or pass --force"
        )
    if force:
        for entry in generated_entries:
            if entry.is_dir():
                raise RuntimeError(f"expected generated artifact is a directory, refusing to delete: {entry}")
            entry.unlink()


def _clear_scene() -> None:
    """Remove Blender's factory objects only; this happens in the disposable process."""

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in list(bpy.data.collections):
        bpy.data.collections.remove(collection)


def _import_source(source: Path) -> None:
    result = bpy.ops.import_scene.gltf(filepath=str(source))
    if "FINISHED" not in result:
        raise RuntimeError(f"Blender did not finish importing {source}")


def _mesh_bounds() -> tuple[Vector, Vector, int, int]:
    """Return evaluated world-space bounds, vertex count, and face count."""

    depsgraph = bpy.context.evaluated_depsgraph_get()
    minimum = Vector((math.inf, math.inf, math.inf))
    maximum = Vector((-math.inf, -math.inf, -math.inf))
    vertex_count = 0
    face_count = 0

    for object_ in bpy.context.scene.objects:
        if object_.type != "MESH" or object_.hide_render:
            continue
        evaluated = object_.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            if not mesh.vertices:
                continue
            vertex_count += len(mesh.vertices)
            face_count += len(mesh.polygons)
            for vertex in mesh.vertices:
                world = evaluated.matrix_world @ vertex.co
                minimum.x = min(minimum.x, world.x)
                minimum.y = min(minimum.y, world.y)
                minimum.z = min(minimum.z, world.z)
                maximum.x = max(maximum.x, world.x)
                maximum.y = max(maximum.y, world.y)
                maximum.z = max(maximum.z, world.z)
        finally:
            evaluated.to_mesh_clear()

    if vertex_count == 0 or face_count == 0:
        raise RuntimeError("source GLB has no renderable mesh faces after import")
    if not all(math.isfinite(value) for value in (*minimum, *maximum)):
        raise RuntimeError("source GLB produced non-finite mesh bounds")
    return minimum, maximum, vertex_count, face_count


def _install_neutral_material() -> None:
    """Use one material in-memory so conditioning is independent of source textures."""

    material = bpy.data.materials.new("ConditionerNeutralMaterial")
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = (0.46, 0.58, 0.78, 1.0)
        principled.inputs["Metallic"].default_value = 0.0
        principled.inputs["Roughness"].default_value = 0.48
    material.diffuse_color = (0.46, 0.58, 0.78, 1.0)

    for object_ in bpy.context.scene.objects:
        if object_.type != "MESH":
            continue
        object_.data.materials.clear()
        object_.data.materials.append(material)


def _configure_render_scene(resolution: int, samples: int) -> tuple[bpy.types.Scene, int]:
    scene = bpy.context.scene
    scene.render.engine = RENDER_ENGINE
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.render.film_transparent = False

    # Blender's Eevee properties have changed names across releases.  Blender 5.2 exposes
    # ``taa_render_samples`` for final renders and ``taa_samples`` for the interactive
    # viewport; configure the former first so the CLI flag affects written PNGs.
    eevee = getattr(scene, "eevee", None)
    if eevee is not None and hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = samples
        effective_samples = int(eevee.taa_render_samples)
    elif eevee is not None and hasattr(eevee, "taa_samples"):
        eevee.taa_samples = samples
        effective_samples = int(eevee.taa_samples)
    else:
        raise RuntimeError("this Blender build does not expose a controllable Eevee render-sample property")

    world = bpy.data.worlds.new("ConditionerWorld")
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (0.035, 0.045, 0.07, 1.0)
        background.inputs["Strength"].default_value = 0.34
    scene.world = world
    return scene, effective_samples


def _new_camera(ortho_scale: float, camera_distance: float) -> bpy.types.Object:
    camera_data = bpy.data.cameras.new("ConditionerCamera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = ortho_scale
    camera_data.clip_start = max(camera_distance / 10000.0, 0.00001)
    camera_data.clip_end = max(camera_distance * 10.0, 100.0)
    camera = bpy.data.objects.new("ConditionerCamera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    return camera


def _new_area_light(name: str, energy: float, size: float) -> bpy.types.Object:
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = energy
    data.shape = "DISK"
    data.size = size
    light = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(light)
    return light


def _look_at(object_: bpy.types.Object, target: Vector) -> None:
    direction = target - object_.location
    if direction.length <= 0.0:
        raise RuntimeError(f"cannot orient {object_.name}: camera/light position equals target")
    object_.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _configure_lighting_for_view(
    camera: bpy.types.Object,
    target: Vector,
    key_light: bpy.types.Object,
    fill_light: bpy.types.Object,
    largest_extent: float,
) -> None:
    """Put the same key/fill rig relative to every camera, avoiding dark back views."""

    rotation = camera.matrix_world.to_quaternion()
    right = rotation @ Vector((1.0, 0.0, 0.0))
    up = rotation @ Vector((0.0, 1.0, 0.0))
    light_distance = largest_extent * 2.4
    camera_offset = camera.location - target
    key_light.location = target + camera_offset * 0.85 + right * (largest_extent * 0.7) + up * (largest_extent * 0.65)
    fill_light.location = target + camera_offset * 0.65 - right * (largest_extent * 0.9) - up * (largest_extent * 0.25)
    _look_at(key_light, target)
    _look_at(fill_light, target)


def _view_specifications(center: Vector, camera_distance: float) -> list[dict[str, Any]]:
    specifications: list[dict[str, Any]] = []
    for name in CANONICAL_VIEW_NAMES:
        direction = VIEW_DIRECTIONS[name]
        position = center - direction * camera_distance
        specifications.append({"name": name, "position": position, "direction": direction})
    return specifications


def _render_views(
    output_dir: Path,
    scene: bpy.types.Scene,
    camera: bpy.types.Object,
    center: Vector,
    camera_distance: float,
    largest_extent: float,
) -> list[dict[str, Any]]:
    energy_scale = max(largest_extent * largest_extent, 0.0001)
    key_light = _new_area_light("ConditionerKey", energy=900.0 * energy_scale, size=largest_extent * 1.6)
    fill_light = _new_area_light("ConditionerFill", energy=275.0 * energy_scale, size=largest_extent * 2.2)
    rendered_views: list[dict[str, Any]] = []

    for specification in _view_specifications(center, camera_distance):
        camera.location = specification["position"]
        _look_at(camera, center)
        _configure_lighting_for_view(camera, center, key_light, fill_light, largest_extent)
        filename = f"{specification['name']}{IMAGE_EXTENSION}"
        image_path = output_dir / filename
        scene.render.filepath = str(image_path)
        result = bpy.ops.render.render(write_still=True)
        if "FINISHED" not in result or not image_path.is_file() or image_path.stat().st_size == 0:
            raise RuntimeError(f"Blender failed to render {specification['name']} view")
        normalize_png_file(image_path)
        rendered_views.append(
            {
                "name": specification["name"],
                "filename": filename,
                "sha256": sha256_file(image_path),
                "bytes": image_path.stat().st_size,
                "camera_position": _as_list(camera.location),
                "camera_target": _as_list(center),
                "view_direction": _as_list(specification["direction"]),
            }
        )

    return rendered_views


def condition(source: Path, output_dir: Path, *, resolution: int, margin: float, samples: int, force: bool) -> Path:
    if source.suffix.lower() != ".glb":
        raise RuntimeError("--source must be a binary GLB (.glb) file")
    if not source.is_file():
        raise RuntimeError(f"source GLB does not exist: {source}")
    if source.parent == output_dir or source == output_dir:
        raise RuntimeError("output directory must not be the source GLB's directory")

    source_sha256_before = sha256_file(source)
    source_bytes = source.stat().st_size
    if source_bytes == 0:
        raise RuntimeError("source GLB is empty")
    _prepare_output_directory(output_dir, force=force)

    _clear_scene()
    _import_source(source)
    minimum, maximum, vertex_count, face_count = _mesh_bounds()
    extents = maximum - minimum
    largest_extent = max(extents.x, extents.y, extents.z)
    if not math.isfinite(largest_extent) or largest_extent <= 0.0:
        raise RuntimeError("source GLB bounds are degenerate; cannot normalize framing")
    center = (minimum + maximum) * 0.5

    # Square output gives the same physical coverage in both camera axes.  The expression
    # below remains correct if a future caller extends this utility to rectangular output.
    ortho_scale = largest_extent * margin
    camera_distance = max(largest_extent * 3.0, 0.1)

    _install_neutral_material()
    scene, effective_samples = _configure_render_scene(resolution, samples)
    camera = _new_camera(ortho_scale, camera_distance)
    rendered_views = _render_views(
        output_dir,
        scene,
        camera,
        center,
        camera_distance,
        largest_extent,
    )

    source_sha256_after = sha256_file(source)
    if source_sha256_after != source_sha256_before:
        raise RuntimeError("source GLB changed while conditioning; refusing to write a provenance manifest")

    manifest: dict[str, Any] = {
        "schema": CONDITION_MANIFEST_SCHEMA,
        "conditioner": {
            "id": CONDITIONER_ID,
            "version": CONDITIONER_VERSION,
            "blender_version": bpy.app.version_string,
            "blender_build_hash": bpy.app.build_hash.decode("utf-8") if isinstance(bpy.app.build_hash, bytes) else str(bpy.app.build_hash),
        },
        "created_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "source": {
            "filename": source.name,
            "sha256": source_sha256_before,
            "bytes": source_bytes,
            "source_unchanged_sha256": source_sha256_after,
            "mesh_vertices_evaluated": vertex_count,
            "mesh_faces_evaluated": face_count,
        },
        "coordinate_frame": {
            "handedness": "right_handed",
            "working_up_axis": "+Z",
            "description": (
                "Bounds, camera positions, and directions are Blender world coordinates after "
                "Blender's glTF importer. The source GLB is not transformed or rewritten. "
                "A front camera looks toward +Y; camera local look is -Z and local up is +Y."
            ),
            "source_asset_convention": "glTF right-handed, Y-up; importer conversion is implicit in Blender.",
            "camera_local_look_axis": "-Z",
            "camera_local_up_axis": "+Y",
        },
        "framing": {
            "projection": "orthographic",
            "normalization": "camera-only: source geometry remains unscaled; ortho_scale derives from largest source extent",
            "center": _as_list(center),
            "axis_aligned_bounds": {"minimum": _as_list(minimum), "maximum": _as_list(maximum)},
            "largest_extent": float(largest_extent),
            "margin": float(margin),
            "ortho_scale": float(ortho_scale),
            "camera_distance": float(camera_distance),
        },
        "render": {
            "engine": RENDER_ENGINE,
            "resolution": [resolution, resolution],
            "samples_requested": samples,
            "samples_effective": effective_samples,
            "image_format": "PNG",
            "color_mode": "RGB",
            "material": "single in-memory neutral Principled BSDF; source materials/textures are not used",
            "lighting": "camera-relative two-area-light rig with fixed world background",
        },
        "views": rendered_views,
    }
    validate_condition_manifest(manifest)
    manifest_path = output_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    verify_condition_package(manifest, output_dir)
    return manifest_path


def main() -> int:
    args = parse_args(_blender_cli_arguments())
    source = _path(args.source)
    output_dir = _path(args.output)
    manifest_path = condition(
        source,
        output_dir,
        resolution=args.resolution,
        margin=args.margin,
        samples=args.samples,
        force=args.force,
    )
    print(f"CONDITION_MANIFEST={manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as error:  # Blender otherwise returns zero for some script errors.
        print(f"CONDITIONER_ERROR: {error}", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)
