# Hackathon handoff - 2026-07-18

This is the current resume point for the local AI detail pipeline, Cube-Bauhaus,
and optional Gaussian PBR work. It records verified state, live processes, and
the next safe actions.

## Working system

### Local AI detail service

- Workspace: `C:\DEV\ai-detail-pipeline`.
- API: `http://127.0.0.1:8092`; interactive API documentation: `/docs`.
- Active WSL configuration: `C:\DEV\ai-detail-pipeline\config.wsl.trellis.toml`.
- It is currently running and `/v1/health` reports `ok`, empty queue, no active
  GPU lease, and the local RTX 3090 available.
- Start command after a reboot:

  ```powershell
  wsl.exe -d Ubuntu-24.04 --exec /home/gregor/miniforge3/bin/mamba run -n meshdetail-service meshdetail --config /mnt/c/DEV/ai-detail-pipeline/config.wsl.trellis.toml --host 127.0.0.1 --port 8092
  ```

- Environments are intentionally separated:
  - `meshdetail-service`: Python 3.11 API/control plane.
  - `trellis`: Python 3.10 isolated CUDA worker.
- Original TRELLIS was verified end-to-end with source commit
  `442aa1e1afb9014e80681d3bf604e8d728a86ee7` and pinned text-large model
  revision `4aad9f4a...`. A real job completed in about 58.5 seconds, used about
  16.47 GB peak VRAM, produced a 1.43 MB / 11,583-triangle GLB, and released GPU
  memory when the worker process exited.
- The service owns provider/model/checkpoint choice. It provides durable
  artifacts, SQLite job/event/cache records, cancellation, GLB validation,
  subprocess and HTTP provider adapters, and an exclusive GPU lease.

### Cube-Bauhaus and the editor bridge

- Checkout: `C:\DEV\Cube-Bauhaus`, source revision
  `7b31801871241c5baae4e81e0c339915f112db2d` plus uncommitted local bridge work.
- Assets are local under `C:\DEV\Cube-Bauhaus\packages` (41 maps in `base`, 476
  GK textures). Default map: `packages\base\two_towers.ogz`.
- Additional verified Quadropolis test maps are installed locally:
  `medieval-sp.ogz`, `idyll.ogz`, and `sauerowalk.ogz`. Each starts and closes
  cleanly in the selection-aware release. Their source revision, licenses,
  archive hashes, and the `sauerowalk` legacy-texture caveat are recorded in
  `C:\DEV\Cube-Bauhaus\QUADROPOLIS_TEST_LEVELS.md`.
- Local build prerequisites are installed in the checkout:
  - GNU Rust toolchain `stable-x86_64-pc-windows-gnu`.
  - Vulkan SDK `1.4.350.0` at `.local\VulkanSDK\1.4.350.0`.
  - WinLibs GCC `16.1.0` at `.local\winlibs`.
- The actively running `C:\DEV\Cube-Bauhaus\cube-bauhaus.exe` is the initial
  whole-world bridge build (PID 24148 at the time of this update). Do not close
  it without saving any user edits.
- The verified **selection-aware replacement** is ready at:

  ```text
  C:\DEV\Cube-Bauhaus\target\x86_64-pc-windows-gnu\release\cube-bauhaus.exe
  SHA-256: 9C0C731CB470FDFCAC7BF970F89F9A20BA58F4CDE1BC260ED9692D860AC99875
  ```

  It has not been copied over the live executable because Windows locks a
  running program and closing it could discard user edits. After the user closes
  the current editor cleanly, replace the root executable with this target build
  and relaunch it.

- The new bridge is model-neutral. In the editor, press Right Alt to release the
  mouse, then use **File -> AI Detail...**. It:
  1. requires Edit mode and a visible-geometry selection;
  2. clips the rendered surface exactly to the selection AABB (no invented cut
     caps through enclosed solids);
  3. converts Cube2 Z-up coordinates to GLB right-handed Y-up;
  4. bakes a centered `[-0.5, +0.5]` unit-box proxy with no node transforms;
  5. uploads it to the local API, submits a model-neutral prompt, and polls in a
     background worker;
  6. saves source, request, server records, canonical result, and
     `result-placement.json` under `C:\DEV\Cube-Bauhaus\ai-detail-jobs\selection-*`.

  `result-placement.json` contains the column-major `world_from_normalized`
  matrix needed to place a returned unit-box GLB back into the map. Blender is
  intentionally not auto-opened because viewing a normalized result without
  applying this placement would be misleading.

- A typed Rust client enforces GLB header/size checks, durable server provenance,
  bounded polling, and no editor-side provider/checkpoint/pipeline controls. A
  safe live upload-only probe passed against the real API; it did not submit a
  model job or acquire the GPU.
- Verification after the selection bridge landed:
  - `cargo test --locked -p cube-world`: 11 passed.
  - `cargo test --locked --bin cube-bauhaus --target x86_64-pc-windows-gnu`:
    7 passed, 1 intentionally ignored live-service probe.
  - GNU release build succeeded.

### Gaussian-splat PBR materials

- Checkout: `C:\DEV\gaussian-splat-pbr-materials`, revision
  `d9aa9127956a395586d6ab2553628eeb43f1ac96`.
- This is optional PBR-atlas recovery after geometry, not a mesh generator or a
  Gaussian-splat reconstructor. Keep it behind a separate material-provider
  boundary.
- Windows virtual environment: `C:\DEV\gaussian-splat-pbr-materials\.venv`.
  Core CLI plus CUDA runtime have been installed and verified:
  `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, Diffusers, Transformers,
  Accelerate, Safetensors, and Segment Anything. `torch.cuda.is_available()`
  sees the RTX 3090; `pbr-surface --help` and `pbr-pixelart --help` work.
- A no-model synthetic capture smoke test completed and writes only local
  artifacts: `C:\DEV\ai-detail-pipeline\scripts\smoke-test-gaussian-pbr.ps1`.
- Blender 5.2 LTS is installed at
  `C:\Program Files\Blender Foundation\Blender 5.2\blender.exe`; the repo's
  UV-capture helper was verified. It accepts OBJ plus texture, not GLB directly.
- No optional model weights have been downloaded. Leave StableNormal, SAM/SAM2,
  Marigold, IntrinsicAnything, and IntrinsicImageDiffusion disabled until their
  checkpoints, revisions, and licenses are explicitly approved. The repository
  is AGPL-3.0-or-later, so do not merge it into a proprietary runtime without a
  licensing decision.

## Architecture boundary

```text
Cube selection / prompt
  -> canonical selected proxy + placement manifest
  -> local validation / condition artifacts
  -> replaceable geometry provider (TRELLIS, ComfyUI, proprietary gateway)
  -> validated canonical unit-box GLB
  -> placement-aware Cube or Blender importer
  -> optional separate PBR-material provider
```

The editor knows only the neutral artifact/job protocol. Model, quantization,
checkpoint, provider-specific options, and remote routing stay behind the service
or gateway configuration boundary.

## Remote German GPU fleet - staged only

No VPN profile, host fingerprint, endpoint, or credential has been supplied, and
no remote connection has been attempted.

- Safe template: `C:\DEV\ai-detail-pipeline\config.remote-gpu-fleet.example.toml`.
- Runbook: `C:\DEV\ai-detail-pipeline\docs\REMOTE_GPU_FLEET_ONBOARDING.md`.
- The template uses an opt-in HTTP provider with environment-only endpoint/token
  variables. It leaves the local baseline as default.
- When access exists, first verify the VPN/host identity, inventory GPU UUIDs,
  bind one isolated worker per selected physical card with
  `CUDA_VISIBLE_DEVICES=GPU-...`, and make each process use logical `cuda`.
- The remote gateway must own its own queue, idempotency, and running-job
  cancellation. The current local HTTP adapter is synchronous and cannot reclaim
  a remote GPU immediately after it has sent a request.

## Safe next actions

1. Save or close the currently open Cube-Bauhaus editor, then replace/relaunch
   the root executable from the verified selection-aware target build above.
2. In the upgraded editor, make a small visible surface selection and submit a
   deliberate prompt through **AI Detail...**. This will use the configured local
   TRELLIS default and consume the local GPU.
3. Inspect the job directory and its placement sidecar. Add a placement-aware
   importer/preview before treating the generated GLB as map-space geometry.
4. Keep Gaussian-PBR optional until a GLB-to-OBJ/UV-capture adapter and licensing
   policy are chosen.
5. Do not configure the remote worker until VPN access and the exact remote
   endpoint/identity are available.

## Safe power-down checklist

1. Save/close Cube-Bauhaus normally; do not use task termination if it has edits.
2. Stop the local API with Ctrl+C in its WSL terminal, or:

   ```powershell
   wsl.exe -d Ubuntu-24.04 --exec sh -lc "pkill -TERM -f 'meshdetail --config /mnt/c/DEV/ai-detail-pipeline/config.wsl.trellis.toml' || true"
   wsl.exe --shutdown
   ```

3. Confirm no `cube-bauhaus`, `meshdetail`, or unexpected model-worker process
   remains before powering off.
