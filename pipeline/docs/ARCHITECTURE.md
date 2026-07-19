# Architecture

## Boundary first, model second

The editor and every model implementation communicate through the same local API:

```text
editor
  |- POST /v1/assets/mesh                 (normalized GLB)
  |- POST /v1/detail-jobs                 (asset, prompt, seed, constraints)
  `- GET  /v1/detail-jobs/{id} / artifact (DetailBundle)

control plane
  |- content-addressed artifacts + SQLite jobs/events/cache
  |- GLB validation, canonical condition manifest, placement/provenance
  |- resource manager (exclusive CUDA lease)
  `- provider registry
       |- passthrough                 implemented baseline
       |- isolated subprocess         implemented transport
       |- HTTP / proprietary          implemented transport, explicit egress gate
       |- TRELLIS variant             worker implementation, separate environment
       |- ComfyUI gateway             opt-in queue/poll/cancel adapter; worker deferred
       `- future models                provider-specific worker wrappers
```

The core never imports `torch`, TRELLIS, ComfyUI nodes, Blender, or a proprietary SDK.
Those dependencies belong to a worker process or service with its own pinned runtime.
When its process exits, custom CUDA allocations are released before the next heavyweight
provider gets the RTX 3090.

## Canonical artifacts

Every source selection is stored by SHA-256. A job creates:

- source mesh GLB;
- `mesh-conditions/v1` manifest (currently source GLB + bounds; it reserves slots for
  deterministic multi-view RGB/depth/normal/mask and SDF artifacts);
- visual output GLB;
- `DetailBundle` with GLB validation (bounds and triangle count when available), placement
  transform, model/device settings, timings, source/output hashes, and adherence mode.

The cache key includes source hash, prompt, seed, constraints, pipeline version,
condition compiler version, provider manifest/version, and provider-specific options.
Changing a checkpoint, quantization profile, or provider configuration cannot silently
reuse an incompatible result.

## Coordinates and safety

`coordinate_space = "unit_box"` means a centered `[-0.5, +0.5]` selection volume. The
editor sends `placement.world_from_normalized` as a 4x4 matrix; the service preserves it
and validates generated output against that selection envelope. The original blockout
remains the collision/occlusion proxy.

`coordinate_space = "world"` validates output against source-surface bounds. It is useful
for non-editor experiments, but the Cube-Bauhaus integration should use normalized
unit-box mode.

Returned GLBs must contain a renderable triangle mesh with accessor data inside their
embedded binary buffer. Outputs with unbaked node transforms are rejected rather than
being incorrectly accepted from mesh-local bounds.

## Provider capabilities

Provider manifests declare inputs, outputs, adherence modes, runtime, VRAM budget, and
egress status. A provider cannot silently downgrade a mesh-plus-text request into
image-only generation. Typical values are:

| Capability | Examples |
| --- | --- |
| Inputs | `mesh_glb`, `prompt`, `condition_manifest`, `multiview_images` |
| Outputs | `mesh_glb`, `pbr_materials` |
| Adherence | `direct_mesh`, `render_conditioned`, `unconstrained` |

The first configured provider is `passthrough`, which proves the contract without making
a claim about generated detail quality. A real provider must return actual adherence mode
and model/checkpoint version.

## Compute policy

- CUDA models obtain an exclusive lease. The scheduler reserves configurable VRAM before
  launching them and re-probes after it owns the lease; a 24 GB model is not automatically
  a safe 24 GB workload.
- Subprocess providers use process exit as the unload strategy. Do not combine TRELLIS,
  TRELLIS.2, custom ComfyUI nodes, and experimental quantized builds in one environment.
- The TRELLIS worker reports both its PyTorch allocator peak and sampled `nvidia-smi`
  peak, because custom CUDA extensions can allocate outside PyTorch accounting.
- Output triangle budgets are enforced from returned primitive accessor counts; an output
  without a renderable/countable triangle mesh is rejected rather than registered.
- A cancelled or timed-out subprocess is stopped as a process group so a `mamba` launcher
  cannot leave a CUDA-owning child behind after the lease is released.
- CPU work does not consume the CUDA lease.
- AMD iGPU/NPU use is provider-specific. Compatible ONNX utilities may use
  DirectML/Windows ML/Vitis AI; arbitrary CUDA/PyTorch 3D models cannot be assumed to run
  there.

## Training is separate from inference

Training or LoRA work must register a versioned model bundle (base checkpoint, dataset
version, config, precision, output hash, evaluation) before being exposed as a provider.
It uses the same exclusive-GPU policy but is not coupled to online inference. A 3090 is
suitable for preprocessing and limited fine-tuning; full base-model training is a
separately scheduled workload.
