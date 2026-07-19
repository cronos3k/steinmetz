# Claude Code Handover — AI Detail Pipeline

Snapshot: 2026-07-18. Workspace: C:\DEV\ai-detail-pipeline.

This is a live handover, not a clean-room setup guide. Preserve the existing user work
and the running MeshDetail service.
Do not delete, reset, or broadly re-clone anything before checking the live state.

## Objective

Build a modular local-first 3D detail/asset pipeline:

    Cube-Bauhaus selection
        -> canonical GLB + placement metadata
        -> MeshDetail API
        -> a swappable provider
        -> detailed/derived GLB

The verified current provider is WSL TRELLIS. ComfyUI is being added as a separate,
image/multiview-conditioned 3D lane, not as a replacement for the existing direct
mesh-detail route. A single RTX 3090 (24 GiB) is the local heavyweight GPU. A future
VPN-connected remote fleet is deliberately not activated until its real host identity,
deployment approval, TLS/authentication, and scheduling rules are known.

## Read-first safety rules

1. Do not resume the cancelled Hugging Face download. The user says an existing
   checkpoint is available on the remote ComfyUI host; verify and use that artifact
   after the host/share is actually reachable.
2. Do not kill or overwrite the user-facing root Cube-Bauhaus executable while the user
   may have an editor session open. The newer selection-aware build is ready separately.
3. Only one heavyweight CUDA model may own the 3090 at a time. TRELLIS and a resident
   ComfyUI process must never coexist intentionally.
4. Keep raw ComfyUI and the gateway loopback-only. Raw ComfyUI uses port 8188; the
   versioned local gateway uses port 8190.
5. Keep Hunyuan remote deployment disabled until a deployment approval is recorded.

## What is verified working

| Component | State | Evidence |
| --- | --- | --- |
| MeshDetail API | Running and idle | http://127.0.0.1:8092/v1/health returned status ok, queue depth 0, no active lease |
| Local GPU | Ready | RTX 3090, 24,576 MiB; latest health check reported about 22.9 GiB free |
| TRELLIS worker | Real generation verified earlier | original TRELLIS source 442aa1e1afb9014e80681d3bf604e8d728a86ee7; model text-large revision 4aad9f4a110329a410974d7f41ce5333a9a1fc87; one real GLB run took about 58.5 s and peaked at about 16.5 GiB |
| Cube-Bauhaus | User ran it successfully and saw a Quadropolis map | Existing root executable remains the older build; do not replace it without the user saving/closing it |
| Curated Quadropolis levels | Installed and smoke-tested | medieval-sp, idyll, sauerowalk; details in Cube-Bauhaus/QUADROPOLIS_TEST_LEVELS.md |
| Blender 5.2 conditioner | Real smoke passed | Six deterministic RGB views plus a hash-checked manifest generated from a fixture GLB |
| Comfy gateway | Implemented and mocked-test verified | Loopback-only v1 gateway, 5 focused tests |
| Core test suite | Passing | 29 passed using C:\DEV\ai-detail-pipeline\.venv\Scripts\python.exe -m pytest -q; one known Starlette/httpx deprecation warning |

## Live process and download state

### MeshDetail API

The active service was started from Windows with:

    wsl.exe -d Ubuntu-24.04 --exec /home/gregor/miniforge3/bin/mamba run -n meshdetail-service meshdetail --config /mnt/c/DEV/ai-detail-pipeline/config.wsl.trellis.toml --host 127.0.0.1 --port 8092

Its active configuration is intentionally unchanged:

    C:\DEV\ai-detail-pipeline\config.wsl.trellis.toml

Do not switch it to the Comfy configuration until a real end-to-end Comfy result and
cancellation test have been captured.

### Hunyuan3D checkpoint — existing remote artifact, not currently reachable

The user supplied this existing checkpoint path:

    D:\NBBLocal\comfyui\ComfyUI_windows_portable\ComfyUI\models\checkpoints\hunyuan3d-dit-v2-mv_fp16.safetensors

At snapshot time this Windows machine has only C: and L: file-system drives; D: is not
mounted, so the path cannot be verified or used locally yet. Treat it as a remote-host
asset until the VPN/share/remote session provides access. Do not pretend that a VPN
endpoint makes it local.

For reference, the initially selected local download candidate was the official
Hunyuan3D-2mv Turbo shape checkpoint:

| Field | Value |
| --- | --- |
| Hugging Face repository | tencent/Hunyuan3D-2mv |
| Immutable revision | 3a761b539b29fe4ff64714813aa9560fd66f5de0 |
| Requested artifact | hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors |
| Expected final bytes | 4,930,777,530 |
| Hugging Face Xet content hash | 866f54758fb31395d5c284eaae303f52e4e70aea7b2570ea99ba84b38d8172cc |
| Destination root | C:\DEV\models\comfyui\hunyuan3d-2mv-3a761b539b29fe4ff64714813aa9560fd66f5de0 |

An attempted local download was stopped immediately after the user disclosed the
existing remote checkpoint. It left only a small cache/config file set beneath:

    C:\DEV\models\comfyui\hunyuan3d-2mv-3a761b539b29fe4ff64714813aa9560fd66f5de0

There is no usable local safetensors file there. Leave the partial cache alone during
handover; it may be cleaned later only after confirming that the remote checkpoint is
available and hashed.

When the supplied D: path becomes accessible, verify it before configuring ComfyUI:

    Get-Item -LiteralPath D:\NBBLocal\comfyui\ComfyUI_windows_portable\ComfyUI\models\checkpoints\hunyuan3d-dit-v2-mv_fp16.safetensors
    Get-FileHash -LiteralPath D:\NBBLocal\comfyui\ComfyUI_windows_portable\ComfyUI\models\checkpoints\hunyuan3d-dit-v2-mv_fp16.safetensors -Algorithm SHA256

Record the observed byte count, model family/version, and SHA-256 in the workflow
manifest. The existing filename says mv_fp16 rather than mv-turbo; do not pair it with a
Turbo workflow until the workflow/checkpoint compatibility is confirmed.

### ComfyUI source checkout — fetched metadata, runtime files incomplete

Target:

    C:\DEV\ComfyUI

The official remote origin is present and the shallow, filtered metadata fetch succeeded:

    83082a51c420a364b15ea5f40d61da74e35b2da5

This is available as FETCH_HEAD, but HEAD is not yet checked out. A broad source checkout
was intentionally stopped to prioritize the long checkpoint transfer. The directory
currently contains only .git metadata plus stale lock files:

    C:\DEV\ComfyUI\.git\index.lock
    C:\DEV\ComfyUI\.git\shallow.lock.interrupted-20260718T204300Z

Before touching those locks, first prove that no ComfyUI git process is alive:

    Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'C:\\DEV\\ComfyUI' -and $_.Name -match 'git' } | Select-Object ProcessId,ParentProcessId,Name,CommandLine

If none are alive, preserve rather than delete the stale index lock:

    Move-Item -LiteralPath C:\DEV\ComfyUI\.git\index.lock -Destination C:\DEV\ComfyUI\.git\index.lock.interrupted-20260718T<timestamp>Z

This C: checkout is an optional local fallback. Prefer inspecting the supplied remote
ComfyUI portable checkout once its host is accessible. If a C: local fallback is needed,
resume the intentionally sparse runtime checkout:

    git -C C:\DEV\ComfyUI sparse-checkout init --cone
    git -C C:\DEV\ComfyUI sparse-checkout set api_server app blueprints comfy comfy_api comfy_api_nodes comfy_config comfy_execution comfy_extras custom_nodes middleware models input output utils alembic_db
    git -C C:\DEV\ComfyUI checkout --detach FETCH_HEAD
    git -C C:\DEV\ComfyUI rev-parse HEAD

It must report the pinned SHA above and contain main.py and requirements.txt before the
Comfy setup scripts will proceed.

## New ComfyUI-related implementation

### 1. Local worker operations layer

Read:

    docs/COMFYUI_3D_WORKER_OPS.md

Key files:

    config.comfyui-3d-worker.example.psd1
    scripts/ComfyUi3dWorker.Common.ps1
    scripts/Initialize-ComfyUi3dWorker.ps1
    scripts/Start-ComfyUi3dWorker.ps1
    scripts/Test-ComfyUi3dWorker.ps1
    scripts/Unload-ComfyUi3dWorker.ps1
    workflows/comfyui-3d/hunyuan3d-2mv-turbo.local.manifest.example.json

The scripts are deliberately fail-closed:

- require a clean, full-SHA-pinned Comfy checkout;
- use a current-user Python 3.11 venv under C:\DEV\ComfyUI\.venv-3d;
- require 22 GiB free VRAM before starting;
- bind only 127.0.0.1:8188;
- force FP16 on the Ampere RTX 3090 and reject an FP8 plan;
- use --disable-api-nodes and --disable-auto-launch;
- call /free and optionally stop only the script-owned Comfy process.

After a reachable ComfyUI checkout and checkpoint have been verified, copy the two
example local files and replace every REPLACE value. If the source checkout and model
are on the same NTFS volume, use a hardlink rather than duplicating the large model:

    New-Item -ItemType HardLink -Path C:\DEV\ComfyUI\models\checkpoints\hunyuan3d-dit-v2-mv-turbo.safetensors -Target C:\DEV\models\comfyui\hunyuan3d-2mv-3a761b539b29fe4ff64714813aa9560fd66f5de0\hunyuan3d-dit-v2-mv-turbo\model.fp16.safetensors

Export the official native Hunyuan3D-2mv Turbo workflow as API-format JSON, hash it,
and fill the local manifest. The official workflow image is:

    https://raw.githubusercontent.com/Comfy-Org/example_workflows/main/3d/hunyuan3d-2/hunyuan3d_2mv_turbo/hunyuan-3d-turbo.webp

Then run the initialize, start, and test scripts from the workspace as described in the
operations guide.

### 2. Versioned Comfy gateway

Implementation:

    workers/comfy_gateway/
    docs/COMFYUI_GATEWAY.md
    config.comfyui-gateway.example.toml

It implements comfy-detail-gateway/v1:

- POST /v1/jobs: multipart source_mesh, condition_manifest, invocation, and
  workflow_manifest with idempotency;
- GET /v1/jobs/{id}: poll and return bounded inline base64 GLB;
- POST /v1/jobs/{id}/cancel: remove queued prompt when supported and forward
  /interrupt for running work.

It owns raw ComfyUI /prompt, /history, /queue, /interrupt, and /view. The MeshDetail
provider never exposes checkpoint names, GPU selection, Comfy nodes, local paths, or
raw Comfy endpoints to Cube.

Do not point MESHDETAIL_COMFY_LOCAL_URL at 8188. The gateway must bind to 8190:

    python -m workers.comfy_gateway --config workers/comfy_gateway/local.toml

The example gateway configuration intentionally cannot be activated yet because the
workflow and model pins are missing.

### 3. Mesh-to-multiview conditioning

Implementation:

    workers/conditioners/blender_multiview_conditioner.py
    workers/conditioners/manifest_contract.py
    workers/conditioners/png_normalize.py
    workers/conditioners/create_fixture_glb.py
    scripts/smoke-test-blender-conditioner.ps1
    docs/BLENDER_MULTIVIEW_CONDITIONER.md

This launches installed Blender 5.2 headlessly, reads a source GLB without saving it,
renders six deterministic orthographic RGB views (front/rear/left/right/top/bottom),
normalizes PNG metadata, and emits a SHA-checked condition manifest. A real smoke output
exists below:

    artifacts/blender-conditioner-smoke-20260718-204821/conditions

The remaining integration task is important:

- Native Hunyuan3D-2mv consumes image/multiview conditions; it does not natively consume
  Cube's selected GLB.
- The gateway correctly refuses a workflow that silently ignores source_mesh.
- Add a separate named render-conditioned pipeline that invokes this Blender conditioner,
  stages the resulting PNG/manifest fields, binds those reviewed fields into the pinned
  Hunyuan workflow, and reports adherence_mode = render_conditioned.
- Do not weaken the existing direct_mesh Cube/TRELLIS pipeline or claim that a Hunyuan
  result is a direct mesh detail result.

### 4. MeshDetail adapter

The model-neutral adapter is already implemented:

    src/ai_detail_pipeline/providers/comfyui.py

It uses a configuration-owned workflow manifest, loopback-only local URLs, strict remote
egress rules, bounded inline GLB results, progress events, CUDA lease participation, and
cooperative cancellation. Its example config stays inactive. The active TRELLIS config
was not changed.

## Cube-Bauhaus state

Repository:

    C:\DEV\Cube-Bauhaus

Original revision:

    7b31801871241c5baae4e81e0c339915f112db2d

The new selection-aware build is ready but was deliberately not copied over the root
executable because the user may still have the editor open:

    C:\DEV\Cube-Bauhaus\target\x86_64-pc-windows-gnu\release\cube-bauhaus.exe
    SHA-256: 9C0C731CB470FDFCAC7BF970F89F9A20BA58F4CDE1BC260ED9692D860AC99875

It adds a local-only AI Detail dialog and saves job artifacts under:

    C:\DEV\Cube-Bauhaus\ai-detail-jobs\selection-*

The handoff uses Cube2 Z-up -> GLB Y-up conversion, clipped selection surfaces,
normalized geometry, a world_from_normalized placement transform, and durable job/result
metadata. Tests previously passed:

    cargo test --locked -p cube-world
    cargo test --locked --bin cube-bauhaus --target x86_64-pc-windows-gnu

Ask the user to save and close the running Cube editor before replacing the root executable.

## Other installed lane: Gaussian PBR materials

Repository:

    C:\DEV\gaussian-splat-pbr-materials

Revision:

    d9aa9127956a395586d6ab2553628eeb43f1ac96

Its Windows venv works with CUDA. The non-AI smoke script works:

    scripts/smoke-test-gaussian-pbr.ps1

Keep it as a separate AGPL provider lane. No optional checkpoint weights were selected or
downloaded because model selection/pinning is unresolved.

## Remote fleet state

There are templates only:

    config.remote-gpu-fleet.example.toml
    docs/REMOTE_GPU_FLEET_ONBOARDING.md

There is no VPN profile, hostname, certificate, token, or GPU inventory handshake in this
workspace. Do not attempt a remote connection until the user supplies access and
deployment approval. The documents still contain historical site references; update
them when the remote environment is formally onboarded.

For a remote lane, validate Microsoft TRELLIS.2 separately on the large-memory remote
GPU before production. It is not a drop-in replacement for the
verified local TRELLIS worker and should remain an independent provider until smoke-tested.

## Suggested continuation order

1. Establish access to the supplied remote ComfyUI portable host/share and verify its
   runtime version and checkpoint hash.
2. Confirm whether hunyuan3d-dit-v2-mv_fp16 is the non-Turbo model and obtain the
   matching official native workflow. Do not substitute a Turbo workflow blindly.
3. Run the Comfy initialize script and verify CUDA from its isolated venv.
4. Stage the model with a hardlink and export/hash the official native API workflow.
5. Run a one-image/multiview Hunyuan smoke directly in ComfyUI; verify an output GLB,
   actual VRAM peak, /free, and cancellation.
6. Connect the gateway to that immutable workflow and exercise submit/poll/cancel with a
   mocked then real tiny job.
7. Implement the explicitly separate Blender-conditioner -> Comfy gateway pipeline and
   run a Cube selection through it. Preserve direct_mesh semantics for TRELLIS.
8. Only then opt into a local Comfy provider configuration for the API.
9. Activate remote workers only after VPN, host identity, and deployment approval.

## Fast re-entry checks

    cd C:\DEV\ai-detail-pipeline
    .\.venv\Scripts\python.exe -m pytest -q
    Invoke-RestMethod http://127.0.0.1:8092/v1/health | ConvertTo-Json -Depth 5
    nvidia-smi
    git -C C:\DEV\ComfyUI rev-parse --verify FETCH_HEAD

Useful existing documents:

- docs/HACKATHON_HANDOFF_2026-07-18.md — previous broad snapshot.
- docs/COMFYUI_3D_WORKER_OPS.md — local Windows worker operations.
- docs/COMFYUI_GATEWAY.md — provider/gateway trust boundary.
- docs/BLENDER_MULTIVIEW_CONDITIONER.md — conditioning contract and smoke use.
- docs/REMOTE_GPU_FLEET_ONBOARDING.md — remote activation checklist.
