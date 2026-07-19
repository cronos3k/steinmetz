# Steinmetz

**The stonemason for game worlds.** Select a rough blockout in the level editor,
type a prompt, and a validated, textured AI-generated mesh replaces it in place —
then persists with the map.

*Steinmetz* is German for *stonemason*: the craftsman who turns a rough-hewn block
into carved ornament. Built for **Worlds in Action Hack [02-LA]** by Team LA45A
(Gregor Koch, Ken Gamble).

![Steinmetz in the editor](docs/hero_dialog_props.png)

*The AI Detail dialog: a text prompt, a pipeline choice, and two textured AI props
placed in `two_towers` — ten accepted props, each carved from its own selection.*

---

## What it is

A **model-neutral, locally-verified pipeline** that closes the loop between a
level editor and AI 3D generation:

```
Cube Bauhaus editor (Rust/Vulkan, Cube 2 octree lineage)
  select -> clip to selection AABB -> centered [-0.5,+0.5] unit-box GLB
          + column-major placement matrix
          + deterministic CPU-rendered orthographic condition views
   |
MeshDetail control plane (local, loopback-only)
  content-addressed assets · GLB/envelope/triangle validation · provenance · cache
  exclusive CUDA lease + VRAM re-probe + automatic reclaim
  provider registry:
    trellis_variant  (local, mesh+prompt)
    comfyui_local    (local Hunyuan3D, render-conditioned, via a hardened gateway)
    tripo_remote     (cloud, render-conditioned, egress-gated: only PNGs leave)
    passthrough      (no-model baseline that proves the whole contract)
   |
validated detailed.glb + placement transform back into the editor world
```

The editor renders orthographic views of your selection with a pure-CPU
rasterizer; those views shape-condition the multiview lanes. Only TRELLIS consumes
the text prompt — and the UI says so. Every result is envelope-validated,
triangle-budgeted, content-addressed, and provenance-stamped before it touches the
map.

## Repository layout

| Path | What |
| --- | --- |
| [`pipeline/`](pipeline) | **MeshDetail** — the model-neutral control plane (Python / FastAPI): provider contract, ComfyUI gateway, validation, GPU-lease manager with automatic VRAM reclaim. |
| [`editor/`](editor) | **Cube Bauhaus** — the native Rust / Vulkan editor (Cube 2 octree lineage) with the AI Detail bridge, CPU condition-view rasterizer, and in-editor result placement + persistence. |
| [`docs/`](docs) | Systems paper (PDF), architecture diagram, screenshots. |

## Verified numbers

- Local Hunyuan3D generation in **~21 s** (~26 s full end-to-end), 6.45 GB peak VRAM
- Local TRELLIS in **58.5 s**
- Cloud Tripo3D in **~117 s** at 499,352 triangles under a forwarded face budget
- A **719,048-triangle** medieval tower reconstructed from four editor-rendered views
- **100+** automated tests; 35/35 community maps parse

## Provider notes & licensing

Model weights and services are the users' responsibility and carry their own
licenses (TRELLIS, Hunyuan3D-2, Tripo3D). Cloud generation is per-job opt-in and
egress-gated. This repository contains the pipeline and editor **source only** —
no model weights, no credentials, no map packages.

## License

**Steinmetz Non-Commercial License** — see [`LICENSE`](LICENSE).

Free for **personal, educational, and research (non-commercial)** use, including
modification and redistribution with attribution. **Commercial use requires a
separate license** from the author: Gregor Koch <gregor.koch@gmail.com>.

Third-party models, services, assets, and map packages carry their own licenses;
this repository grants no rights to them.

## Status

Hackathon project. The editor and pipeline run locally on a single RTX 3090.
See [`docs/`](docs) for the full write-up.
