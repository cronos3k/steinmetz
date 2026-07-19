# Verified Render-Conditioned Cube-to-Hunyuan Pipeline - 2026-07-18

The previously open integration gap is closed: a Cube-style unit-box selection now flows
through MeshDetail to the ComfyUI gateway with genuine mesh conditioning, and the
validated result returns through the normal artifact pipeline. Everything is local and
loopback-only; the VPN/remote fleet remains off.

## Verified end-to-end run

MeshDetail job `67209972aebb4bc4885094c91ce68113` (2026-07-18):

```text
unit-box source GLB (290,468 triangles, bounds ~[-0.49, 0.49])
  -> POST /v1/assets/mesh (validated, content-addressed)
  -> POST /v1/detail-jobs  pipeline=comfyui_local, coordinate_space=unit_box
  -> exclusive CUDA lease (min_vram 8192 MiB + 1536 MiB reserve)
  -> comfyui adapter -> gateway 127.0.0.1:8190 (WSL -> Windows via mirrored networking)
  -> gateway Blender 5.2 headless render of staged source (six views, hash-verified manifest)
  -> front/right views bound into pinned Hunyuan3D-2mv Turbo FP16 workflow
  -> ComfyUI 127.0.0.1:8188 generation
  -> gateway output_scale 0.5 -> unit box
  -> MeshDetail GLB/envelope/triangle validation -> registered detailed.glb
```

Result: succeeded in ~26 s; `adherence_mode = render_conditioned`; output 235,264
triangles, bounds within the padded unit box; provider version string pins model,
workflow hash, ComfyUI commit, and gateway build.

## Gateway rc2 (workers/comfy_gateway)

New capabilities, all covered by tests (11 gateway tests green; core suite 29 green):

1. **Client-supplied condition images**: `POST /v1/jobs` accepts optional multipart
   `condition_images` parts named `<view>.png` (canonical views front/rear/left/right/
   top/bottom). PNG magic, per-image size cap, and required-view coverage are enforced;
   image hashes join the idempotency digest. This is the preferred lane for the Cube
   editor, which renders its own selection views.
2. **Server-side conditioner fallback** (`[conditioner]` config): when a caller sends no
   images, the gateway runs the pinned headless Blender multiview conditioner on the
   staged source GLB in a background thread, verifies the hash-checked
   `condition-manifest.json` (`workers/conditioners/manifest_contract.py`), stages the
   bound views into ComfyUI input, and enqueues on the next poll via an atomic claim.
   Cancellation during conditioning kills the render process before ComfyUI is ever
   contacted. A `kind = "external_command"` variant exists for tests only.
3. **`condition_image.<view>` binding source** satisfies `require_source_mesh_binding`
   (the views are deterministic renders of the staged source mesh, so the selection
   genuinely constrains generation). The live config keeps
   `require_source_mesh_binding = true` and `adherence_mode = "render_conditioned"`.
4. **`workflow.output_scale`**: deterministic uniform scaling of all mesh POSITION
   accessors in the returned GLB (float32 VEC3 only; fails closed otherwise), with
   accessor min/max rewritten. 0.5 maps Hunyuan's ~[-1,1] output into the
   [-0.5, 0.5] unit box. Recorded in result metadata as `output_scale`.

Both lanes were verified live against the real worker before the MeshDetail run
(client-image job and Blender-fallback job both `render_conditioned`, bounds <= 0.493).

## Topology change: WSL mirrored networking

`C:\Users\Gregor\.wslconfig` now sets `networkingMode=mirrored` so the WSL-hosted
MeshDetail API reaches the Windows-hosted gateway on `127.0.0.1:8190`. Nothing listens
beyond loopback. The active service configuration is now
`config.wsl.trellis-comfy.toml` (TRELLIS unchanged and still the default pipeline;
`comfyui_local` is opt-in per job) started with:

```powershell
wsl.exe -d Ubuntu-24.04 --exec sh -lc "MESHDETAIL_COMFY_LOCAL_URL=http://127.0.0.1:8190 exec /home/gregor/miniforge3/bin/mamba run -n meshdetail-service meshdetail --config /mnt/c/DEV/ai-detail-pipeline/config.wsl.trellis-comfy.toml --host 127.0.0.1 --port 8092"
```

One resource manager (this MeshDetail instance) owns the 3090 lease for both the
TRELLIS and Comfy lanes, preserving the one-heavy-model-at-a-time rule.

## Cube editor renders (implemented and tested)

The Cube-Bauhaus bridge now renders deterministic front/right orthographic views of
the selection itself, with a pure-CPU rasterizer over the normalized selection buffers
(no Vulkan involvement, no new dependencies):

- `crates/cube-world/src/view_render.rs`: `render_condition_view()` — 512px ortho
  views, half-extent 0.625 (1.25 margin over the unit box), z-buffered, double-sided,
  flat Lambert with a neutral blue-grey material; view semantics match the Blender
  conditioner after glTF axis conversion.
- `export_glb_normalized_selection_with_mesh()` exposes the normalized mesh buffers;
  the existing export API is unchanged.
- `run_detail_job()` saves `view-front.png` / `view-right.png` atomically in each
  `ai-detail-jobs\selection-*` directory and lists them in `local-job.json` under
  `condition_views`. A render failure degrades gracefully and never fails the job.
- Tests: cube-world 15 passed (4 new: coverage/shading, determinism, front-vs-right
  divergence, degenerate handling); bin crate 7 passed, 1 pre-existing ignored.
- New GNU release build (selection bridge + view renders), NOT yet copied over the
  possibly-running root editor executable:

  ```text
  C:\DEV\Cube-Bauhaus\target\x86_64-pc-windows-gnu\release\cube-bauhaus.exe
  SHA-256: CDD8D6198FC74CC622F82640E2B41965EDE2BE3E8848D7412E174721D496798D
  ```

  This supersedes the earlier selection-aware build (9C0C731C...). Replace the root
  executable only after the user saves/closes any open editor session.

## Client-image forwarding through MeshDetail (implemented and verified 2026-07-19)

The control plane now carries editor renders end to end:

- `POST /v1/assets/condition-image` (multipart `png`, 16 MiB cap, PNG-magic check,
  content-addressed as `image/png`).
- `DetailJobCreate.condition_images`: optional map of canonical view names to
  artifact ids; provider capability gated (`condition_images` input token — only
  `comfyui_local` declares it, TRELLIS keeps rejecting); artifact existence and
  media type validated; sorted (view, sha) pairs join the cache key.
- The comfyui adapter forwards each referenced artifact as a
  `condition_images` multipart part named `<view>.png` to the gateway.
- Suites after the change: main 37 passed, gateway 11 passed.
- Live verification: a `comfyui_local` job with uploaded front/right PNGs
  succeeded `render_conditioned` in 24.2 s; the gateway's Blender-fallback
  directory count did not change and the view staged into ComfyUI was
  byte-identical (SHA-256) to the uploaded PNG — the client images provably
  conditioned the model.

The editor side is wired too: the AI Detail dialog has a pipeline selector
(`default` / `comfyui_local`), and for `comfyui_local` the job worker uploads its
two view renders and references them in the job request, degrading gracefully to
the Blender fallback on upload failure. Rust tests: cube-world 15, bin 12 (+1
ignored). Current staged editor build:

```text
C:\DEV\Cube-Bauhaus\target\x86_64-pc-windows-gnu\release\cube-bauhaus.exe
SHA-256: 3CB1B1ADA13744273889A642D4C38CB7C282544D295D56C84E266D6983FCBFA9
```

## Gaussian-PBR materials lane: weights pinned and verified (2026-07-19)

All optional model weights are downloaded, pinned, hashed, and wired
(manifest: `C:\DEV\models\pbr\DOWNLOADED_MODELS.json`, ~33 GB total):

| Model | Revision | License |
| --- | --- | --- |
| segment-anything ViT-H | sam_vit_h_4b8939 | Apache-2.0 |
| Stable-X/yoso-normal-v0-3 | 2202fcb6 | CC-BY-NC-4.0 (weights) |
| Stable-X/stable-normal-v0-1 | 4362d11c | CC-BY-NC-4.0 (weights) |
| prs-eth/marigold-iid-appearance-v1-1 | e7280a0a | Apache-2.0 |
| prs-eth/marigold-iid-lighting-v1-1 | 08c3930b | Apache-2.0 |

StableNormal weights are junctioned into
`C:\DEV\gaussian-splat-pbr-materials\sn_cache\`; Marigold resolves from the HF
cache by repo id. The no-model smoke passes, and a real
`pbr-pixelart --normals stablenormal` invocation loaded the pinned YOSO turbo
pipeline on the 3090, produced normal/height/ORM maps in ~4.7 s, and released
the GPU. NOTE: the CC-BY-NC weight licenses make StableNormal evaluation-only
until a commercial-use review; Marigold and SAM are Apache-2.0.

## Open items

- Blender's own GPU usage during conditioning is small but unmeasured under load;
  the CUDA lease covers the whole gateway job window, so contention is bounded.
- The staged editor build (3CB1B1AD...) still needs to replace the root
  executable once the user closes any open editor session.
- Project name decided 2026-07-19: **Steinmetz** (see README.md). Code
  identifiers keep their current names until a deliberate rename; reserving the
  PyPI/crates.io names and a distinct GitHub org (e.g. `steinmetz-3d`) is still
  open for the user.
