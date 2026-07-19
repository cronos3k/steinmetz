# Local Setup

## Current machine facts

The local machine has an RTX 3090 with 24 GB VRAM and 31 GB system RAM. GPU passthrough
to `Ubuntu-24.04` in WSL is verified. Use native Windows Python for the lightweight
control-plane development loop if convenient, but use WSL/Linux for actual TRELLIS and
other CUDA/custom-operator model environments.

## Control plane

From PowerShell:

```powershell
Copy-Item config.example.toml config.toml
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\meshdetail.exe --config config.toml --host 127.0.0.1 --port 8090
```

Visit `http://127.0.0.1:8090/docs`. The default `passthrough` provider makes an uploaded
GLB traverse the full service without loading a checkpoint.

## TRELLIS variant worker

The upstream project is Linux/NVIDIA focused, so put its pinned checkout and environment
in WSL. Keep it separate from the control-plane `.venv`.

```bash
# WSL Ubuntu shell; choose a location with enough disk for model files.
git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git ~/src/TRELLIS
cd ~/src/TRELLIS

# Follow upstream setup for the exact pinned commit. It needs a compatible CUDA toolkit
# for custom extensions; do not mix this environment with TRELLIS.2 or ComfyUI.
# https://github.com/microsoft/TRELLIS#installation
```

After the upstream environment and checkpoint are verified, run the orchestrator inside
WSL so invocation paths are Linux paths. This machine has a working configuration in
[config.wsl.trellis.toml](../config.wsl.trellis.toml); its API process uses the separate
Python 3.11 `meshdetail-service` environment and launches the Python 3.10 `trellis`
environment only for model work.

```bash
/home/gregor/miniforge3/bin/mamba create -y -n meshdetail-service python=3.11 pip
/home/gregor/miniforge3/bin/mamba run -n meshdetail-service \
  python -m pip install -e /mnt/c/DEV/ai-detail-pipeline
/home/gregor/miniforge3/bin/mamba run -n meshdetail-service \
  meshdetail --config /mnt/c/DEV/ai-detail-pipeline/config.wsl.trellis.toml \
  --host 127.0.0.1 --port 8092
```

The model worker is [workers/trellis_variant_worker.py](../workers/trellis_variant_worker.py).
For the exact source/runtime/model revisions and measured 3090 benchmark, see
[VERIFIED_LOCAL_DEPLOYMENT.md](VERIFIED_LOCAL_DEPLOYMENT.md).

The checkpoint is set only by `TRELLIS_MODEL` in the provider configuration. Do not put a
checkpoint path in public `provider_options`; the worker intentionally rejects it. The
current configuration caps per-job texture size at the tested 1024 pixels.

Pin the first text-large bundle rather than letting model references follow `main`:

```bash
python /mnt/c/DEV/ai-detail-pipeline/scripts/pin_trellis_bundle.py \
  --target-dir /home/gregor/models/trellis-variant-large
```

It writes `bundle-manifest.json` with upstream revisions and file hashes, and rewrites a
local pipeline manifest so all decoder/CLIP dependencies resolve from that pinned bundle.

Start with Cube-Bauhaus ramps, sloped walls, thin beams, and a box. Record visual fit,
triangle count, device-level VRAM peak, and output-envelope violations. Do not enable
editor integration until this benchmark proves acceptable adherence.

`examples/trellis-variant-manual-benchmark.json` is the exact shape of a first manual
worker invocation. It is a local-machine example, so replace its `/home/gregor/...` paths
with the paths used on the target host.

## ComfyUI and auxiliary models

Install ComfyUI in a separate pinned environment/worktree. Treat workflow JSON and custom
node versions as a provider implementation, not as the control plane. A wrapper worker
translates the provider contract into `/prompt` calls and returns results; the core still
owns caching and validation.

Small depth/segmentation/normal utilities may be added as ONNX worker providers. Test each
against CPU, AMD iGPU/DirectML, or NPU runtime availability; the core only guarantees CUDA
and CPU scheduling.
