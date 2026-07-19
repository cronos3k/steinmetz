"""Create a tiny asymmetric GLB fixture through Blender for conditioner smoke tests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bpy


def _args() -> list[str]:
    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a disposable asymmetric GLB fixture.")
    parser.add_argument("--output", required=True, help="New .glb fixture path")
    args = parser.parse_args(_args())
    output = Path(args.output).expanduser().resolve()
    if output.suffix.lower() != ".glb":
        parser.error("--output must end in .glb")
    if output.exists():
        parser.error(f"refusing to replace existing fixture: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0, location=(0.0, 0.0, 0.0))
    sphere = bpy.context.active_object
    sphere.name = "FixtureCore"
    bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.32, radius2=0.08, depth=1.3, location=(0.62, -0.12, 0.65))
    cone = bpy.context.active_object
    cone.name = "FixtureAsymmetricMarker"
    cone.rotation_euler = (0.3, 0.0, 0.45)
    bpy.ops.export_scene.gltf(filepath=str(output), export_format="GLB", export_materials="NONE")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("Blender did not write the fixture GLB")
    print(f"FIXTURE_GLB={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

