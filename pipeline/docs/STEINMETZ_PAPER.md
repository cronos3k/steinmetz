# Steinmetz: A Local-First AI Mesh-Detailing Pipeline Inside a Real Level Editor

*Hackathon submission — July 2026*

## Abstract

**Steinmetz** (German: *stonemason* — the craftsman who turns a rough-hewn block into carved ornament) closes the gap between blocking out a game level and detailing it. It integrates AI 3D generation directly into a working level editor — **Cube Bauhaus**, a Rust/Vulkan editor in the Cube 2 octree lineage — through **MeshDetail**, a model-neutral local control plane. An artist selects geometry in the editor, types a prompt, and gets back a validated, correctly placed detailed mesh from any of three interchangeable providers: a local TRELLIS variant worker (mesh + text), a local Hunyuan3D-2mv Turbo lane behind a hardened ComfyUI gateway (render-conditioned), or the Tripo3D cloud API (egress-gated so only two rendered PNGs ever leave the machine). Every result is content-addressed, envelope-validated, provenance-stamped, and cached. Measured on a single RTX 3090: TRELLIS generates in 58.5 s at a 16.5 GB device-level VRAM peak; Hunyuan3D-2mv Turbo in ~21 s at a 6.45 GB peak; Tripo3D returns in ~117 s with the requested face budget honored. The system is covered by 56 control-plane and 14 gateway Python tests, 27 Rust tests, and a 35/35 map-parsing integration check.

## 1. The problem

Level blockouts are fast. Detail is slow: the octree-and-texture workflow that makes a Cube-lineage editor pleasant for roughing out a space makes ornate geometry — carved doorways, cluttered crates, weathered walls — a grind.

AI 3D generation should help, but in practice it is disconnected in three ways:

1. **Disconnected from editors.** Models live in notebooks and web UIs. Getting a generated mesh back into the map at the right position, scale, and orientation is manual labor.
2. **Unvalidated.** Nothing checks that the output is a renderable GLB, fits the selected volume, or respects a triangle budget before it lands in your project.
3. **Provider-locked.** Each model has its own environment, API shape, VRAM appetite, and license terms. Swapping models means rewriting the integration.

## 2. The solution: a control plane, not a wrapper

Steinmetz puts a small, strict service — MeshDetail, a FastAPI application with content-addressed artifact storage and SQLite job/event/cache records — between the editor and every model. The editor speaks one neutral protocol; providers plug in behind a versioned contract (`detail-provider/v1`).

```text
Cube Bauhaus editor (Rust/Vulkan, Cube2 octree lineage)
  |  select -> clip to selection AABB -> centered [-0.5,+0.5] unit-box GLB
  |  + column-major world_from_normalized placement matrix
  |  + deterministic CPU-rendered orthographic condition views (front/right PNG)
  v
MeshDetail control plane (local, loopback-only)
  |- POST /v1/assets/mesh, /v1/assets/condition-image   (content-addressed, SHA-256)
  |- POST /v1/detail-jobs                               (prompt, seed, constraints, pipeline)
  |- GET  /v1/detail-jobs/{id}                          (poll, events, cancel, download)
  |- GLB/envelope/triangle validation, provenance, cache
  |- resource manager: exclusive CUDA lease + VRAM re-probe + reclaim
  `- provider registry
       |- trellis_variant   isolated WSL subprocess     mesh+prompt, direct_mesh
       |- comfyui_local     comfy-detail-gateway/v1     render_conditioned (Hunyuan3D-2mv Turbo)
       |- tripo_remote      egress-gated HTTPS          render_conditioned (cloud, PNGs only)
       `- passthrough       no-model baseline that proves the whole contract
  v
validated detailed.glb + placement transform back into the editor world
```

The core never imports `torch`, TRELLIS, ComfyUI nodes, or Blender. Every heavyweight model lives in its own pinned environment and connects through the contract, so swapping a model changes an adapter, never the editor.

Three properties do the heavy lifting:

- **Content-addressed everything.** Source meshes, condition images, and outputs are stored by SHA-256. The cache key includes the source hash, prompt, seed, constraints, pipeline version, condition-compiler version, and the provider's manifest/version — so changing a checkpoint or quantization profile can never silently reuse an incompatible result.
- **Strict validation.** Returned GLBs must contain a renderable triangle mesh with accessor data in the embedded buffer; outputs with unbaked node transforms are rejected. Bounds are checked against the selection envelope (5% padding on the unit box) and triangle budgets against actual primitive accessor counts.
- **Exclusive GPU leasing.** One CUDA model owns the RTX 3090 at a time. The scheduler reserves configured VRAM (plus a 1,536 MiB global reserve), re-probes free memory after it holds the lease, terminates cancelled subprocess workers as a whole process group, and — when admission fails — can ask the loopback gateway to unload warm ComfyUI models via a maintenance endpoint before failing the job. TRELLIS releases from a 16.5 GB peak back to the 854 MB desktop baseline on worker exit.

## 3. The editor loop

In Cube Bauhaus: enter Edit mode, select geometry, open **File → AI Detail…**. The dialog exposes exactly three things — a prompt, a pipeline selector (`default` / `comfyui_local` / `tripo`), and Submit. There are deliberately no model, checkpoint, or GPU controls in the editor; the service owns those.

On submit, the bridge (all local, all reproducible):

1. **Clips** the visible surface exactly to the selection AABB — no invented cut caps through enclosed solids.
2. **Normalizes**: converts Cube2 Z-up to glTF right-handed Y-up and bakes a centered `[-0.5, +0.5]` unit-box GLB with no node transforms, alongside a column-major `world_from_normalized` placement matrix.
3. **Renders condition views** with a pure-CPU software rasterizer over the exact exported vertex/index buffers (`crates/cube-world/src/view_render.rs`): 512 px orthographic front and right views, z-buffered, double-sided flat Lambert shading, a 1.25 framing margin matching the Blender conditioner — byte-reproducible across machines, no Vulkan involvement, no new dependencies.
4. **Submits** through a typed Rust client that enforces GLB header/size checks, bounded polling, and durable local records under `ai-detail-jobs\selection-*` (source, request, server events, canonical result, and `result-placement.json`).

For render-conditioned pipelines the two view PNGs are uploaded as content-addressed condition images and referenced in the job; a live check confirmed the image staged into ComfyUI was byte-identical (SHA-256) to the editor's upload — the selection provably conditioned the model. If the upload fails, the gateway degrades gracefully to rendering its own views from the staged source mesh with headless Blender 5.2, using a hash-verified condition manifest.

The validated result comes back as a unit-box GLB plus the preserved placement transform that maps it into map coordinates. The original blockout remains the collision/occlusion proxy.

## 4. Three provider lanes, measured

All numbers below are from verified runs recorded in the repository's deployment documents and the service's job database (RTX 3090, 24 GB).

| Lane | Where | Conditioning | Adherence mode | Time | Peak VRAM | Output |
| --- | --- | --- | --- | ---: | ---: | --- |
| TRELLIS variant | Local (WSL subprocess) | source mesh + text prompt | `direct_mesh` | 58.5 s worker (71.5 s API stage) | 16,469 MB device / 10,528 MB PyTorch | 1.43 MB textured GLB, 11,583 tris, bounds valid under 5% padding |
| Hunyuan3D-2mv Turbo (FP16) | Local (ComfyUI gateway) | 2 orthographic render views | `render_conditioned` | ~21 s worker; ~26 s full MeshDetail job | 6,450 MB device | 264,116 tris (worker bench); 235,264 tris within padded unit box (end-to-end) |
| Tripo3D v3.1 | Cloud (egress-gated) | 2 render-view PNGs only | `render_conditioned` | 116.6 s | 0 (off the local lease) | 499,352 tris against a 500,000 `face_limit` budget |

Notes grounded in the verified runs:

- The TRELLIS gap between the 10.5 GB PyTorch allocator peak and the 16.5 GB `nvidia-smi` peak is real and expected — custom CUDA extensions allocate outside PyTorch accounting. The worker reports both; admission uses the conservative device-level number. That measurement is why the provider requires 18,432 MiB before launch.
- The end-to-end Hunyuan run took a 290,468-triangle unit-box selection through upload, CUDA lease, gateway Blender conditioning, generation, a deterministic `output_scale = 0.5` rescale of Hunyuan's ~[-1, 1] output into the unit box, and full validation — succeeding in ~26 s.
- Tripo runs on a synthetic `remote` device with `min_vram_mb = 0`, so a cloud job can proceed even while TRELLIS or the gateway holds the 3090. The first live multiview run came back at 1,429,458 triangles against a 500,000 budget, so the adapter now forwards the job's triangle constraint as Tripo's `face_limit`; the next run returned 499,352 triangles — under budget. A later editor-driven job ("a medieval chest") succeeded in 195 s at 474,340 triangles with bounds inside the unit box.

**Egress policy.** `routing.mode = "local_only"` is the default; the Tripo lane requires an explicit `allow_remote` opt-in per job. Even then, only the client-rendered condition-view PNGs are transmitted — the source mesh, the prompt, and the condition manifest never leave the machine. Cancellation of a cloud job is local-only (the v3 API exposes no cancel endpoint; the adapter stops polling and marks the job cancelled).

## 5. Engineering highlights

**The `comfy-detail-gateway/v1` protocol.** The control plane never calls ComfyUI's raw mutable `/prompt` API. A separately versioned loopback gateway owns workflow JSON, custom nodes, checkpoint selection, and queue mechanics, and exposes three endpoints: multipart job submission with `Idempotency-Key` (condition-image hashes join the idempotency digest), polling with a bounded inline base64 GLB result, and idempotent cancellation. A running-job cancel was verified live: `/interrupt` produced `execution_interrupted` at the KSampler node; cancelling during Blender conditioning kills the render process before ComfyUI is ever contacted. `require_source_mesh_binding = true` in the live config means a workflow that would silently ignore the selection is refused.

**Hash-pinned everything.** The Hunyuan checkpoint is pinned by revision and SHA-256 (`172d7a98…`, 4,930,777,530 bytes, verified against Hugging Face LFS metadata); the workflow JSON by SHA-256 (`e88f4e69…`, extracted from the official Comfy-Org example and re-verified against the pinned ComfyUI commit `83082a51`); TRELLIS by source commit `442aa1e1` and model revisions; the provider version string carried into every result's provenance pins model, workflow hash, ComfyUI commit, and gateway build. Condition manifests hash every PNG, with volatile Blender render metadata stripped first so equivalent headless renders produce stable bytes.

**Fail-closed operations.** The ComfyUI worker scripts require a clean, full-SHA-pinned checkout and 22 GiB free VRAM before starting, bind only `127.0.0.1:8188`, force FP16 on Ampere and reject FP8/GGUF plans, and disable API nodes and auto-launch. Local providers accept only loopback HTTP; remote providers require `egress = true`, HTTPS, and environment-only credentials.

**WSL mirrored networking.** The MeshDetail API runs in a WSL Python environment while the ComfyUI gateway is Windows-native. WSL2's default NAT cannot reach Windows `127.0.0.1`, so the deployment uses `networkingMode=mirrored` — both services stay strictly loopback-only while one resource manager owns the 3090 lease across both the TRELLIS and Comfy lanes.

## 6. Test coverage

| Suite | Count | What it proves |
| --- | ---: | --- |
| Control-plane pytest | 56 | API, GLB validation, resource manager, subprocess safety, provider manifests, ComfyUI adapter, Tripo adapter, conditioner contract |
| Gateway pytest | 14 | Queue/poll/cancel, idempotency, condition-image handling, conditioner fallback, output scaling |
| Rust (cube-world) | 15 | Selection export, view-render coverage/shading, determinism, front-vs-right divergence, degenerate handling |
| Rust (editor bin) | 12 (+1 ignored live probe) | AI Detail bridge, client bounds, job records |
| Map-parse integration | 35/35 | Every installed community `.ogz` map (25 pre-existing + 10 newly curated Quadropolis levels, all hash-recorded with licenses) parses via `cube_world::load_ogz` |

The `passthrough` provider deserves a mention: a deterministic no-model baseline that exercises jobs, validation, cache, placement, and provenance end-to-end — so the contract is tested independently of any model's behavior.

## 7. Try it

1. Start the MeshDetail service with the combined configuration (`config.wsl.trellis-comfy.toml`), which publishes the `default` (TRELLIS), `comfyui_local`, and `tripo` pipelines; interactive API docs live at `/docs`.
2. Launch Cube Bauhaus and load one of the bundled community maps (e.g. `medieval-sp`).
3. Enter Edit mode, select a chunk of visible geometry — a wall segment, a doorway — and open **File → AI Detail…**.
4. Type a prompt, pick a pipeline, and submit. The status line tracks export, upload, queueing, generation, and validation; everything the job produced (source proxy, condition views, server records, result GLB, placement sidecar) is preserved in a per-job directory.
5. Inspect `detailed-selection.glb` with `result-placement.json` — the column-major matrix that places the unit-box result exactly into the map volume you selected.

## 8. Honest limitations

- **Render-conditioned lanes ignore the text prompt.** Hunyuan3D-2mv's native workflow is multiview-image-conditioned with no text input, and Tripo's multiview API has no confirmed prompt parameter — the adapter transmits only `model`, `files`, and `face_limit`, and records an explicit warning on every job that the prompt was not sent. Only the TRELLIS lane consumes the prompt today.
- **Accepted props are overlay objects, not octree geometry.** Results render textured in the editor at their exact placement and persist per-map via a props sidecar, but they are not converted into the map's cube octree — they don't participate in the engine's collision or occlusion, and live as referenced GLB assets beside the map file.
- **TRELLIS `direct_mesh` is an input contract, not an adherence guarantee.** The model voxelizes the source at 64³; benchmarking on ramps, thin beams, and openings is the declared next gate.
- **License geography.** The published Hunyuan3D license excludes the EU, UK, and South Korea. The operator confirmed this machine is physically in the United States, so the local lane is license-eligible; the configuration deliberately keeps that model local-only and out of any excluded region.
- **Optional PBR lane licensing.** The separate, optional material-recovery lane pins some CC-BY-NC-4.0 weights (StableNormal), making it evaluation-only pending a commercial-use review; the Marigold and SAM weights are Apache-2.0.

## 9. Why this matters

Most AI-for-3D demos show a model. Steinmetz shows a *system*: a real editor, a strict contract, three genuinely different providers behind it, and measured evidence — timings, VRAM peaks, triangle counts, hashes — for every claim. The bet is that the durable value in AI-assisted level design is not any single model, but the validated, provenance-carrying, model-neutral loop between the artist's selection and the placed result. Models will keep changing. The contract is built so they can.
