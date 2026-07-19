# Blender multi-view conditioner

This is a local, headless Blender 5.2 utility that turns an immutable source GLB into a
small condition package: six canonical RGB PNGs plus a hash-verified JSON manifest. It
is deliberately a conditioner, not a model provider: it does not contact ComfyUI, select
a checkpoint, upload anything, or change the active TRELLIS service.

Its executable script is
[`workers/conditioners/blender_multiview_conditioner.py`](../workers/conditioners/blender_multiview_conditioner.py).
Run it with Blender rather than the system Python:

```powershell
$blender = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
& $blender --background --factory-startup --python .\workers\conditioners\blender_multiview_conditioner.py -- `
  --source C:\path\to\selection.glb `
  --output C:\path\to\job-123\mesh-conditions
```

The output directory must be new or empty. Re-running into a prior condition package
requires `--force`, and even then the utility only removes its own six named PNGs and
`condition-manifest.json`; it refuses directories or unrelated files.

## What it renders

The source GLB is imported into Blender's disposable process. The script computes the
evaluated world-space bounds, then uses an orthographic camera whose scale is the largest
extent times a fixed margin (default 1.25). It does **not** bake, scale, save, or otherwise
rewrite the source GLB. The source's SHA-256 is computed before and after rendering and a
change aborts manifest creation.

The material is replaced only in memory with a neutral blue Principled material; this makes
the conditions stable even when a source uses missing textures. A two-area-light rig is
placed relative to each camera so that rear and bottom views remain readable. Rendering uses
factory startup, Blender 5.2's `BLENDER_EEVEE` (Eevee), RGB PNG, 512px square output by
default, and a fixed world background.

| View | Camera position relative to framing center | Camera view direction |
| --- | --- | --- |
| `front` | `-Y` | `+Y` |
| `rear` | `+Y` | `-Y` |
| `left` | `-X` | `+X` |
| `right` | `+X` | `-X` |
| `top` | `+Z` | `-Z` |
| `bottom` | `-Z` | `+Z` |

All values in `condition-manifest.json` are Blender world coordinates **after** Blender's
glTF import conversion. The manifest explicitly says that the working frame is
right-handed, Z-up. It records the original GLB hash/size, evaluated bounds, center,
orthographic scale, render settings, camera vectors, each PNG's byte count, and each PNG's
SHA-256. The schema is `ai-detail-pipeline/condition-manifest/v1` and its portable
validator is [`workers/conditioners/manifest_contract.py`](../workers/conditioners/manifest_contract.py).
Blender normally embeds render date/time/duration text in PNG metadata; the utility removes
only that volatile metadata before hashing, so equivalent headless renders on the same
pinned Blender/runtime have stable PNG bytes as well as stable pixels.

## Bounded real smoke test

The smoke test creates a temporary asymmetric primitive GLB through Blender, conditions it
at 256px, and validates all six PNG hashes. It does not overwrite any existing directory:

```powershell
.\scripts\smoke-test-blender-conditioner.ps1
```

Pass `-RunDirectory C:\safe\new\directory` to choose the output location or
`-Resolution 512` for the normal resolution. The fixture generator is only for testing;
actual jobs should use the immutable selection proxy exported from Cube-Bauhaus.
If the local PowerShell execution policy blocks project scripts, invoke the same bounded
test without changing machine policy:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smoke-test-blender-conditioner.ps1
```

## Present boundary and limitations

- The conditioner accepts binary `.glb` files only. It requires a renderable mesh with
  faces and non-degenerate bounds.
- It produces separate RGB views, not a ComfyUI workflow JSON, a packed image grid,
  depth/normal/mask passes, or a generated mesh. A model-specific gateway must explicitly
  declare how it consumes this manifest before using it for inference.
- Texture appearance is intentionally not preserved: the output is geometry-oriented
  neutral shading. Transparent, animated, skinned, point-cloud, or non-mesh source content
  is outside this first conditioner.
- It is CPU-safe preprocessing in concept, but Blender itself may use GPU rendering
  depending on its local configuration. Keep it outside the one-heavy-model-at-a-time
  GPU lease until its resource behavior is measured on the 3090.
- This is local-only. It makes no network request and is not a remote/fleet deployment
  mechanism.
