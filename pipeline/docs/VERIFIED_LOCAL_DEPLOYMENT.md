# Verified Local TRELLIS Deployment

This is the first real local provider deployment on the RTX 3090 host. It is a
reproducible inference benchmark, not a claim that TRELLIS is ready for every
blockout shape.

## Pinned runtime

| Component | Verified value |
| --- | --- |
| Worker OS/runtime | WSL `Ubuntu-24.04`, Miniforge env `trellis`, Python 3.10 |
| TRELLIS source | `442aa1e1afb9014e80681d3bf604e8d728a86ee7` |
| FlexiCubes submodule | `815e075a2a400d06c48d94c347674344ed6ae5c5` |
| CUDA compiler / C++ compiler | CUDA 11.8.89 / GCC 11.4 |
| Torch stack | `torch 2.4.0+cu118`, `torchvision 0.19.0+cu118`, `xformers 0.0.27.post2+cu118` |
| Supporting extensions | `spconv-cu118 2.3.8`, `kaolin 0.18.0`, `nvdiffrast 0.4.0`, `diff-gaussian-rasterization 0.0.0` |
| Text-model bundle | `microsoft/TRELLIS-text-large@4aad9f4a110329a410974d7f41ce5333a9a1fc87` |
| Decoder bundle | `JeffreyXiang/TRELLIS-image-large@25e0d31ffbebe4b5a97464dd851910efc3002d96` |
| CLIP bundle | `openai/clip-vit-large-patch14@32bd64288804d66eefd0ccbe215aa642df71cc41` |

The locally rewritten, self-contained model bundle is at
`/home/gregor/models/trellis-variant-large` (about 12 GB). Its
`bundle-manifest.json` contains component file hashes. The lightweight API service has
its own Python 3.11 WSL environment (`meshdetail-service`); it never imports the TRELLIS
stack itself.

## Working service configuration

[config.wsl.trellis.toml](../config.wsl.trellis.toml) is the active local configuration.
It requires **19,968 MiB free** before launch: 18,432 MiB for this provider plus the
1,536 MiB global reserve. Start it in WSL:

```bash
/home/gregor/miniforge3/bin/mamba run -n meshdetail-service \
  meshdetail --config /mnt/c/DEV/ai-detail-pipeline/config.wsl.trellis.toml \
  --host 127.0.0.1 --port 8092
```

The control plane grants the CUDA lease before re-probing free VRAM. It launches the
worker with `mamba run -n trellis` in a private process group, then terminates the entire
group on cancellation/timeout and releases all model allocations by process exit.

## Measured API benchmark

Input: a normalized cube GLB, seed `44`, prompt “rugged sci-fi crate …”, 1024-pixel
texture bake, 95% mesh simplification. The request went through upload, durable queue,
conditions artifact, exclusive CUDA lease, subprocess worker, strict GLB
buffer/accessor/triangle/envelope validation, provenance, and artifact registration. The
public request did not contain a model path; the worker used only its pinned local
`TRELLIS_MODEL` configuration.

| Measurement | Result |
| --- | ---: |
| TRELLIS worker time | 58.5 s |
| API provider stage | 71.5 s |
| GPU baseline / peak | 854 MB / 16,469 MB (`nvidia-smi`) |
| PyTorch allocator peak | 10,528 MB |
| Output | 1.43 MB textured GLB, 11,583 triangles |
| Output bounds | approximately `[-0.501, +0.501]`; valid under 5% unit-box padding |
| GPU after worker exit | 854 MB used / 23,469 MB free |

The difference between PyTorch’s 10.5 GB figure and the 16.5 GB device-level peak is
expected: TRELLIS custom CUDA extensions allocate outside the PyTorch allocator. The
worker records both values in its `ProviderResult.metadata`; admission is deliberately
based on the conservative device-level observation.

## Next benchmark gate

Run the same path on representative ramps, sloped walls, thin beams, and openings before
enabling editor delivery. TRELLIS variant voxelizes the supplied mesh at 64 cubed, so
`direct_mesh` describes its input contract, not a guarantee of detailed geometric
adherence.
