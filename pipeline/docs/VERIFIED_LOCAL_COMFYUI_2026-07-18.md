# Verified Local ComfyUI Hunyuan3D-2mv Turbo Deployment - 2026-07-18

The Windows-native ComfyUI 3D worker and the versioned comfy-detail-gateway are now
verified end-to-end on the local RTX 3090. The VPN/remote fleet remains off; everything
below is local-only and loopback-only. The active MeshDetail configuration
(`config.wsl.trellis.toml`) was not changed.

## Pinned runtime

| Component | Verified value |
| --- | --- |
| ComfyUI source | `C:\DEV\ComfyUI` at `83082a51c420a364b15ea5f40d61da74e35b2da5` (sparse cone checkout; clean) |
| Worker venv | `C:\DEV\ComfyUI\.venv-3d`, Python 3.11.9, `torch 2.13.0+cu130`, CUDA available, device capability 8.6 |
| Checkpoint | `tencent/Hunyuan3D-2mv@3a761b539b29fe4ff64714813aa9560fd66f5de0`, `hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors` |
| Checkpoint bytes / SHA-256 | `4,930,777,530` / `172d7a989b99f66af760da0080d8c6f6350c72609536cf0c55b87a4afa574e45` (matches HF LFS metadata at the pinned revision) |
| Checkpoint location | `C:\DEV\models\comfyui\hunyuan3d-2mv-3a761b...\hunyuan3d-dit-v2-mv-turbo\model.fp16.safetensors`, hardlinked to `C:\DEV\ComfyUI\models\checkpoints\hunyuan3d-dit-v2-mv-turbo.safetensors` |
| Workflow | `workflows/comfyui-3d/hunyuan3d-2mv-turbo.workflow.json` (API format), SHA-256 `e88f4e69cf4dc82e3bcea6c6fad4c2ccae3e7260e3dc614cef1800c536938e7d` |
| Workflow provenance | Extracted from the official Comfy-Org example webp; UI-format original kept as `hunyuan3d-2mv-turbo.workflow.ui.json`; node input names verified against the pinned ComfyUI source |
| Manifest | `workflows/comfyui-3d/hunyuan3d-2mv-turbo.local.manifest.json` (no placeholders) |
| Worker config | `config.comfyui-3d-worker.local.psd1` (loopback `127.0.0.1:8188`, FP16 forced) |
| Gateway config | `workers/comfy_gateway/local.toml` (loopback `127.0.0.1:8190`) |

Precision note: the user requested "quantized checkpoints". On the Ampere 3090 the
correct quantization level is FP16 (no native FP8 path; the fail-closed scripts reject
FP8/GGUF plans). The FP16 Turbo checkpoint is the quantized profile in use.

## Measured worker benchmark

Input: official example `front.png` + `right.png` multi-view conditioning, seed 42,
20 steps, octree resolution 256.

| Measurement | Result |
| --- | ---: |
| Execution time (model already staged, first load included) | ~21 s |
| Device-level peak VRAM (2 s sampling) | 6,450 MB |
| Output | 9.5 MB GLB, 264,116 triangles, 1 mesh/primitive |
| Output structure | glTF 2.0, no unbaked node transforms, bounds ~[-0.44..0.44, -0.98..0.98, -0.44..0.45] |
| `/free` unload | Model released; idle server retains ~1 GB CUDA context; ~22.6 GiB free after unload |
| Running-job cancel (`/interrupt`) | `execution_interrupted` at the KSampler node |

The 6.45 GB peak is far below the conservative 18,432 MiB admission in the example
gateway provider config; a measured admission of ~8 GiB plus reserve would be defensible
after more varied runs.

## Verified gateway protocol run

`comfy-detail-gateway/v1` on `127.0.0.1:8190` against the live worker:

- `POST /v1/jobs` (multipart source_mesh + condition_manifest + invocation +
  workflow_manifest, Idempotency-Key): accepted, `queued`.
- `GET /v1/jobs/{id}`: polled to `succeeded`; bounded inline base64 GLB returned
  (10.3 MB, valid `glTF` header, declared length matches); result carried
  `adherence_mode = "unconstrained"` and the pinned model_version string.
- Seed binding (`workflow.bindings: seed -> node 3 KSampler.seed`) confirmed by new
  geometry for a new seed.
- `POST /v1/jobs/{id}/cancel` on a running job: `cancel_forwarded = true`, final
  status `cancelled`.

## Deliberate scope limits

1. `require_source_mesh_binding = false` in `local.toml` is a smoke-only setting. The
   native Hunyuan3D-2mv workflow is image/multiview conditioned and ignores the
   uploaded source mesh; the gateway honestly reports `unconstrained`. Do not expose
   this to Cube selections as mesh-adherent detail.
2. The Blender-conditioner -> gateway `render_conditioned` pipeline is still the
   open integration task: the gateway currently stages only the source mesh and
   condition manifest, not condition PNGs, and has no binding source for images.
3. The MeshDetail `comfyui_local` provider is not yet activated. Before activation,
   prove that the WSL-hosted API can reach the Windows-hosted gateway on loopback
   (WSL2 default networking cannot reach Windows `127.0.0.1`; mirrored networking or
   an alternative topology is required). Do not widen either service beyond loopback.
4. Hunyuan3D 2.0 license: EU/UK/South Korea excluded. Operator confirmed 2026-07-18
   that this machine and all local resources are physically in the United States
   (an earlier EU claim in MODEL_DECISIONS.md was a mistaken inference from OS
   language settings), so local use is license-eligible. The LA-local-only scope
   stands; never deploy Hunyuan3D to the German fleet.
5. One 3090 owner at a time still applies: run `Unload-ComfyUi3dWorker.ps1`
   (optionally `-StopServer`) before starting a TRELLIS job.

## Script fix landed

`scripts/Initialize-ComfyUi3dWorker.ps1`: the inline `python -c` CUDA probe was mangled
by Windows PowerShell 5.1 quote handling; the probe now runs from a file written to the
runtime directory. Install lock: `.runtime/comfyui-3d/comfyui-3d-install-lock.json`.
