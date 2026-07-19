# Windows-native ComfyUI 3D Worker Operations

This is the **local operations layer** for a separate Windows-native ComfyUI worker at
`C:\DEV\ComfyUI`. It complements the model-neutral
[ComfyUI gateway contract](COMFYUI_GATEWAY.md); it does not replace it, expose ComfyUI
to the network, or alter the active WSL TRELLIS configuration.

The scripts deliberately do not clone ComfyUI, download checkpoint weights, install
anything as Administrator, or touch `config.wsl.trellis.toml`. A partial clone is treated
as unsafe and setup stops before creating a venv inside it.

## Initial local profile

The initial candidate is the documented, native ComfyUI **Hunyuan3D-2mv Turbo**
multi-view image-to-shape workflow. ComfyUI's documentation says it natively supports
Hunyuan3D-2mv, documents the Turbo checkpoint under `models/checkpoints`, and emits GLB
assets under `ComfyUI/output/mesh`; it also says native support does not yet include
texture/material generation. The worker therefore produces a geometry-stage GLB, not a
PBR-textured asset. See the [official ComfyUI Hunyuan3D-2 tutorial](https://docs.comfy.org/tutorials/3d/hunyuan3D-2).

The Hunyuan3D 2.0 community license currently excludes the European Union, United
Kingdom, and South Korea. This profile is therefore **LA-local only** and must never be
deployed to the German/EU fleet. Confirm the then-current license and physical deployment
location before manually staging a checkpoint. The restriction is recorded in the local
config and workflow manifest; it is not inferred from IP address or Windows locale. See
the [published Tencent license](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE).

The RTX 3090 is Ampere. Use **FP16** for this profile; it has no native FP8 Tensor Core
path. Do not select an FP8 workflow or an unvalidated GGUF/quantized custom node merely
to fit additional models. Quantization remains a separate, reproducible provider
experiment after the FP16 workflow is measured.

## Files and trust boundaries

| Item | Purpose |
| --- | --- |
| [config.comfyui-3d-worker.example.psd1](../config.comfyui-3d-worker.example.psd1) | Copy to an ignored local config, pin the full ComfyUI SHA, select only `127.0.0.1`, and name the workflow manifest. |
| [hunyuan3d-2mv-turbo.local.manifest.example.json](../workflows/comfyui-3d/hunyuan3d-2mv-turbo.local.manifest.example.json) | Copy to a local manifest after exporting native workflow JSON and manually hashing its checkpoint. |
| [Initialize-ComfyUi3dWorker.ps1](../scripts/Initialize-ComfyUi3dWorker.ps1) | Creates/reuses a current-user venv, installs CUDA PyTorch and the pinned checkout's requirements, and writes a package lock. It never downloads model weights. |
| [Start-ComfyUi3dWorker.ps1](../scripts/Start-ComfyUi3dWorker.ps1) | Verifies source/workflow/model hashes, local-only bind, idle MeshDetail state, and no active NVIDIA compute owner before starting. |
| [Test-ComfyUi3dWorker.ps1](../scripts/Test-ComfyUi3dWorker.ps1) | Verifies `/system_stats` and rejects a non-loopback listener. |
| [Unload-ComfyUi3dWorker.ps1](../scripts/Unload-ComfyUi3dWorker.ps1) | Refuses a nonempty queue, calls native `/free`, and can stop only the process recorded by the start script. |

The actual model files and local manifests stay outside source control. The active
pipeline configuration remains unchanged.

## Safe setup

1. Finish the source clone separately and pin it to a full SHA. The folder must contain
   `main.py` and `requirements.txt`, its `HEAD` must equal the local config's
   `ExpectedCommit`, and tracked files must be clean. The scripts reject a moving branch
   tip and an in-progress clone.
2. Copy the configuration template, replace `ExpectedCommit` with the resolved full SHA,
   and leave `BindHost = "127.0.0.1"` unchanged.
3. Run the initializer from a non-elevated PowerShell:

   ```powershell
   Copy-Item .\config.comfyui-3d-worker.example.psd1 .\config.comfyui-3d-worker.local.psd1
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Initialize-ComfyUi3dWorker.ps1
   ```

   It follows ComfyUI's current NVIDIA guidance of installing CUDA PyTorch first, then
   `requirements.txt`, in an isolated venv. The resulting package versions are written to
   `.runtime\comfyui-3d\comfyui-3d-install-lock.json` for a future exact-pin update. The
   per-process `ExecutionPolicy Bypass` avoids changing a machine or user execution
   policy; it is not an elevated installation.
4. Export the native Hunyuan3D-2mv Turbo workflow from ComfyUI, save the JSON beside the
   manifest, calculate its SHA-256, and copy the manifest template to the configured
   non-example filename. Manually stage the exact checkpoint at the declared relative
   path and record its SHA-256. The start script will not fetch it on demand.
5. Start and verify only after the manifest and its artifacts validate:

   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Start-ComfyUi3dWorker.ps1
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\Test-ComfyUi3dWorker.ps1
   ```

   The server is started hidden at `http://127.0.0.1:8188` with `--cuda-device 0`,
   `--force-fp16`, `--disable-auto-launch`, and `--disable-api-nodes`. Use `-Foreground`
   on the start script only for diagnosis.

## One 3090 owner at a time

The native ComfyUI process and WSL TRELLIS worker are separate runtimes, so neither can
reliably unload the other. The local detail API's lease alone is not sufficient protection
against an independently resident ComfyUI process.

```text
TRELLIS job finishes
        |
confirm MeshDetail queue/lease idle + 3090 free VRAM meets the configured threshold
        |
start ComfyUI -> queue one 3D job -> wait for queue idle
        |
Unload-ComfyUi3dWorker.ps1 [optionally -StopServer]
        |
nvidia-smi confirms the 3090 meets the configured free-VRAM threshold
        |
start next TRELLIS job
```

`Unload-ComfyUi3dWorker.ps1` refuses to unload a queued/running workflow. By default it
calls ComfyUI's `/free` with both `unload_models` and `free_memory`; add `-StopServer` to
release the Python CUDA context as well. That switch can terminate only a PID written by
the companion start script after checking that its command line belongs to this
`C:\DEV\ComfyUI` checkout. It never kills an unknown GPU process.

On Windows WDDM, `nvidia-smi` can list desktop applications with `N/A` process memory, so
the scripts enforce a conservative **free-VRAM threshold** rather than insisting on an
empty process table. If the 3090 does not meet that threshold after unload, do not start
TRELLIS. Resolve the heavyweight owner deliberately first. The start script has no bypass
for this rule.

## Gateway later, not raw editor access

Once the native workflow has a real smoke-test result and cancellation test, place a
small, versioned local gateway beside this worker. Configure the main API using the
separate [gateway guide](COMFYUI_GATEWAY.md) and its inactive example configuration. The
gateway owns raw `/prompt` calls, workflow injection, output collection, and queue
cancellation; Cube and the main API never receive a model path, model URL, quantization
choice, or ComfyUI command line.

Use distinct loopback ports: raw ComfyUI is `127.0.0.1:8188`; the versioned gateway is
`127.0.0.1:8190`; `MESHDETAIL_COMFY_LOCAL_URL` points to **8190**, never directly to
ComfyUI. When the MeshDetail API remains in WSL while both Windows-native processes are
used, prove that the WSL API can reach the Windows gateway before activation. Do not solve
a reachability problem by widening either service beyond loopback.

Hunyuan3D-2mv Turbo is image/multi-view to shape, whereas the existing verified TRELLIS
worker accepts the Cube selection mesh plus detail prompt. Keep them as distinct provider
capabilities until a render-conditioning adapter is tested; do not present the initial
ComfyUI workflow as a drop-in mesh-detail replacement.
