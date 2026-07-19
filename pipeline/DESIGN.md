# AI Mesh-Detailing Pipeline for Cube-Bauhaus — Design & Handoff

_Status: the provider-neutral local control plane is implemented in this repository and
the first isolated original-TRELLIS variant worker has completed API-managed runs on the
local RTX 3090. See `docs/VERIFIED_LOCAL_DEPLOYMENT.md` for the pinned runtime and
measured VRAM/time results. Additional model workers remain intentionally isolated._

> **Implementation correction (authoritative):** Sections 5.2, 7, 8, 9, 10, and 11 below
> describe the original briefing. Where they conflict with the implementation, use
> `README.md`, `docs/ARCHITECTURE.md`, `docs/PROVIDER_CONTRACT.md`, and
> `docs/MODEL_DECISIONS.md` instead. The service is now asynchronous (`/v1/assets/mesh`,
> `/v1/detail-jobs`, `/v1/artifacts`) and model-neutral. Original TRELLIS is the first
> `mesh + text` experiment; TRELLIS.2 is image-to-3D / mesh-plus-image texturing rather
> than a drop-in mesh-plus-text geometry provider. Hunyuan3D 2.1 is disabled because its
> published license excludes EU use. The local RTX 3090 runs one heavyweight WSL/Linux
> worker at a time, with a VRAM safety reserve and device-level telemetry for custom CUDA
> extensions that do not appear in PyTorch allocation counters.

---

## 1. Goal

Author a space as a blocky **OGZ blockout** in **Cube-Bauhaus**, then let the user
**select a volume** of that world, give a **text prompt**, and get back an
**AI-generated detailed mesh** that fits the selected volume — placed back into the
world around that part of the blockout. Think of it as an in-editor **"AI detail brush."**

---

## 2. System overview — three repos compose into one pipeline

| Repo | Role |
|---|---|
| **Cube-Bauhaus** (Rust/Vulkan) | Author + export blocky level geometry (GLB/FBX). Source of the *blockout* and the *volume selection*. |
| **pbr-from-pixelart** (Python) | Turn flat pixel-art diffuse tiles → full PBR maps (normal, height, ORM) via Vision-LLM + procedural math (+ optional StableNormal). This is the **material engine**. |
| **AI detail step** (new, this design) | Take a selected volume mesh + text prompt → generate a detailed mesh. |

Key insight: **pbr-from-pixelart already solves the material/texture layer.** The new work
is only the *geometry-detail* step and the glue that binds it into the editor.

---

## 3. Geometry representation — IMPORTANT: NOT voxels

Confirmed by reading `crates/cube-world/src/octree.rs` and `geometry.rs`:

- An **octree** for spatial subdivision, but each leaf `Cube` stores **12 edge bytes**,
  each holding two 4-bit endpoints (0–8) → **per-corner deformation**.
- A leaf is therefore a **deformed hexahedron** (ramps, slopes, bevels, slanted walls),
  **not** an occupancy voxel. Per-face textures + materials (air/water/lava/glass/clip).
- `build_mesh()` faithfully ports Cube2's `visibletris()`/`gencubeverts()` to emit a
  **standard triangle mesh** with correct winding and texgen UVs.

**Consequence for the AI step:** condition on the section as a **general surface mesh**,
NOT as a voxel grid. Voxelizing would discard the deformation (ramps/slopes) that carries
the design intent. (An earlier assumption that "cube world = voxels" was wrong and is
corrected here.)

---

## 4. Core interaction

```
Editor: select volume (AABB)  +  text prompt
        │
        ▼  export selection as GLB + world transform (normalize to unit box)
        │
        ▼  POST to /generate on the GPU box   { glb, prompt, seed }
        │
        ▼  shape+text-conditioned AI generation  (mesh in → detailed mesh out)
        │
        ▼  editor imports returned GLB, places it at the selection transform
           (original blockout kept as collision/occlusion proxy)
```

---

## 5. Components

### 5.1 Region GLB export  (Cube-Bauhaus change — SMALL)
`build_mesh()` currently walks the whole world via `for_each_leaf`. The octree already
has AABB-scoped traversal: `for_each_leaf_mut_in_aabb()`, `lookup_at()`, `subdivide_to()`.
A region export = run the same face-emission logic filtered to a selection AABB (or a
subtree at a chosen octree scale) and emit **GLB + a JSON transform manifest**.
Touch points: `crates/cube-world/src/export.rs`, `geometry.rs`.

### 5.2 `/generate` service  (new — on the GPU box)
Small **FastAPI** service (same pattern as the Whisper server stood up this session).
Clean Rust↔Python boundary. See §7 for the contract.

### 5.3 Async editor UX
Generation takes seconds→minutes, so it must not block the UI. Editor submits a job,
shows a placeholder in the selection, swaps in the result when it returns.

### 5.4 Placement / registration
Normalize the selection to a **unit box** before sending; store the inverse transform;
apply on return so the mesh lands exactly in the volume. Keep the original blockout as
the **collision proxy** beneath the visual mesh.

### 5.5 Caching / determinism
Cache keyed by `hash(selection geometry + prompt + seed)`. Reselecting the same
volume+prompt returns instantly; fixed seed keeps re-runs deterministic. (Mirrors the
content-dedup approach already used in pbr-from-pixelart.)

### 5.6 Texturing
Feed generated meshes (or their tiles) through **pbr-from-pixelart** for material
consistency across the world. This is where the three repos finally chain.

---

## 6. Pipeline (end to end)

```
OGZ blockout ─▶ export selection subtree as GLB (deformed-hex mesh) + transform
                 │
                 ▼
        shape+text-conditioned AI gen on GPU box  (mesh + prompt → detailed mesh)
                 │
                 ▼
        retopo / UV / texture (pymeshlab, xatlas, pbr-from-pixelart)
                 │
                 ▼
        place back via transform → GLB → Unreal / Unity / Godot
```

---

## 7. `/generate` API contract (proposed)

```
POST /generate    (multipart/form-data or JSON+base64)
Request:
  glb:      binary  (the selected volume as a mesh)
  prompt:   string  (style/detail instruction)
  seed:     int     (optional; default random, echo back for reproducibility)
  strength: float   (optional 0..1; how far to deviate from input geometry)
Response 200:
  glb:      binary  (detailed mesh, normalized to the same unit box as input)
  seed:     int     (the seed actually used)
  meta:     { model, version, gen_seconds }

GET /health  →  { status, gpu, vram_total, vram_free, model_loaded }
```

Editor stores the selection's world transform locally and re-applies it to the returned
(unit-box-normalized) mesh. The service stays stateless.

---

## 8. Tech stack

- **Model (primary):** TRELLIS 2 (shape-conditioned) — compare against **Hunyuan3D-2.1**.
- **ML runtime:** Python **3.10 / 3.11** (NOT 3.13/3.14 — those lack wheels for these
  repos; learned the hard way this session), PyTorch CUDA, managed with **conda/mamba**
  (handles system CUDA + xformers/flash-attn far better than a bare venv).
- **Service:** FastAPI + uvicorn.
- **Mesh processing:** Blender/`bpy` (headless), `trimesh`, `xatlas` (UV unwrap),
  `pymeshlab` / InstantMeshes (retopo/decimate).
- **Materials:** pbr-from-pixelart (existing).
- **Interchange:** GLB + JSON manifest.

---

## 9. Hardware / deployment

- **Target GPU boxes:** `srvm` (RTX 3090, 24 GB) and/or the A6000 (48 GB) Linux server
  over VPN. Either handles full-quality TRELLIS 2 / Hunyuan3D 2.1; 24 GB is comfortable,
  48 GB is generous.
- **Linux is the native platform** for these tools (custom CUDA rasterizers, xformers,
  flash-attn "just work") — strongly preferred over Windows for the GPU service.
- **VRAM notes:** Hunyuan3D 2.1 shape ~10 GB, texture ~21 GB; 2.5 ~16 GB shape+texture.
  All fit 24 GB. Whisper-scale low-VRAM tricks are NOT needed here.

---

## 10. Open risks & de-risking plan

1. **THE risk — "mesh + text → shape-respecting mesh."** The exact combo (geometry
   condition *and* a text prompt, output adhering to the selected volume) is the
   research-y unknown. **De-risk first, before any editor integration:**
   stand up `/generate` on the GPU box, hand it ONE manually-exported selection GLB +
   a prompt, and check: does it honor the volume?
   - Route A (start here): **shape-conditioned generation + text** (TRELLIS 2 shape /
     Hunyuan3D shape branch).
   - Route B (fallback): **multi-view render → image+text-to-3D** (looser shape adherence,
     easier to wire).
2. **Seams** between adjacent generated sections → generate with overlap/context padding,
   or section at natural boundaries (rooms/walls).
3. **Registration/scale** → unit-box normalization + stored inverse transform.
4. **Style/determinism** → fixed seed + shared style prompt per biome + hash cache.

---

## 11. First milestone

Get **one selection** through the full loop:
export one region GLB + manifest from Cube-Bauhaus → run shape-conditioned gen on the
GPU box → place the result back with correct transform. Prove seam/registration on ONE
before scaling to a world. Do **not** build editor integration until Route A vs B is
settled by the standalone `/generate` test.

---

## 12. Environment facts established this session (machine: GODA)

- **GODA** = Acer Nitro AN517-41 laptop, Windows 10 Pro (build 19045), user `gregor`.
  GPU: RTX 3080 Laptop (8 GB) + AMD Radeon.
- **Whisper dictation** installed & verified at `D:\whisper-dictation` (Python 3.13 venv,
  torch 2.6.0+cu124, CUDA working, model cached). Not part of this pipeline; separate task.
- **Python gotcha:** system default `python` is 3.14 → **no PyTorch wheels**. Use 3.13 on
  Windows / 3.10–3.11 on the Linux GPU box.
- **OpenSSH Server enabled permanently on GODA** (sshd Automatic + running, firewall TCP 22,
  default shell PowerShell). See `scripts/enable-ssh-server.ps1`.
- **`srvm` (192.168.1.234)** pings but **SSH port 22 was closed/timed out** at handoff —
  sshd needs starting/firewall opening on that box before remote work.
