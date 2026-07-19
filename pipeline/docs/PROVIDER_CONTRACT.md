# Provider Contract

The core API is model-neutral. Provider adapters implement `detail-provider/v1` and
return `detail-provider-result/v1`.

## Isolated subprocess workers

The core launches the configured command as:

```text
<command...> --invocation <job-workdir>/invocation.json --result <job-workdir>/result.json
```

`invocation.json` contains the public invocation plus local file paths for immutable
artifacts:

```json
{
  "provider_api": "detail-provider/v1",
  "job_id": "...",
  "source_mesh": { "id": "<sha256>", "media_type": "model/gltf-binary" },
  "condition_manifest": { "id": "<sha256>" },
  "prompt": "ornate sci-fi doorway",
  "seed": 1234,
  "quality_profile": "draft",
  "constraints": { "coordinate_space": "unit_box", "envelope_padding": 0.05 },
  "provider_options": {},
  "artifact_paths": {
    "source_mesh": "/.../source.glb",
    "condition_manifest": "/.../mesh-conditions.json"
  },
  "device": { "id": "cuda:0" }
}
```

The worker writes a result JSON inside the same work directory. `mesh_glb_path` must be
relative to that directory or resolve within it.

```json
{
  "provider_result_api": "detail-provider-result/v1",
  "mesh_glb_path": "detailed.glb",
  "adherence_mode": "direct_mesh",
  "model_version": "checkpoint-or-commit",
  "timings_ms": { "model": 12345 },
  "warnings": [],
  "metadata": {
    "peak_vram_mb": 18000,
    "torch_peak_vram_mb": 11000,
    "nvidia_smi_peak_vram_mb": 18000
  }
}
```

The core validates GLB structure, bounds, and the requested triangle budget (when GLB
primitive counts are available) before registering output. A result declaring an
adherence mode absent from its manifest is rejected.

The provider manifest may contain an `environment` mapping of simple string/number values.
The subprocess adapter validates names and applies it only to that worker process. It uses
an allowlisted base environment rather than inheriting the API process wholesale, so an
HTTP-provider credential cannot leak into a local model worker. Use the mapping for
non-secret execution settings such as `TRELLIS_SOURCE`, `TRELLIS_MODEL`, and
`ATTN_BACKEND`; keep credentials only in the API process's dedicated secret environment
variables.

## Approved remote/proprietary adapters

An HTTP provider must declare `execution_kind = "http"`, `devices = ["remote"]`, and
`egress = true`. The job must explicitly request
`routing.mode = "allow_remote"`; `local_only` is the default. Endpoint and credentials
come from environment variables, never job JSON or the artifact database.

The adapter posts multipart `source_mesh`, `condition_manifest`, and an `invocation` JSON
string. It expects a JSON result with the same result API and base64 `mesh_glb_base64`.
A proprietary model therefore changes only its adapter/worker: local storage, condition
creation, validation, cache, and editor placement remain unchanged.

## TRELLIS worker

[workers/trellis_variant_worker.py](../workers/trellis_variant_worker.py) implements the
upstream original TRELLIS `run_variant(mesh, prompt)` route behind this contract. Run it
only from the isolated Linux TRELLIS environment. Its manifest should pin the upstream
commit, model/checkpoint hash, CUDA/PyTorch runtime, `simplify`, and `texture_size`.

The worker reports `direct_mesh`, but this means direct mesh is supplied to the model; it
does not prove visual or spatial adherence. Its 64-cubed source voxelization makes
benchmark validation mandatory for ramps, slopes, and thin blockout features.

Checkpoint selection is not a public `provider_options` setting. The TRELLIS worker
requires a local `TRELLIS_MODEL` path from its provider configuration, rejects unknown
options, and currently allows only `simplify` and a bounded `texture_size` per job.

## ComfyUI gateway workers

The `comfyui` adapter is an opt-in HTTP adapter for a separately versioned gateway next
to ComfyUI. It is not a direct wrapper around ComfyUI's `/prompt` API. The gateway owns
workflow JSON, custom nodes, checkpoint and quantization selection, GPU allocation, and
queue recovery; the public request remains the canonical provider invocation.

The adapter posts immutable artifact bytes to `POST /v1/jobs`, polls
`GET /v1/jobs/{id}`, and forwards cancellation to `POST /v1/jobs/{id}/cancel`. It accepts
only a bounded inline base64 GLB result and leaves all GLB/envelope/triangle validation to
the core. A configured `workflow_manifest` string is part of the provider manifest and
therefore cache identity. See [COMFYUI_GATEWAY.md](COMFYUI_GATEWAY.md) for the exact
`comfy-detail-gateway/v1` protocol and inactive configuration template.
