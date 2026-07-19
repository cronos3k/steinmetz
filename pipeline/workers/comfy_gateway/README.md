# Comfy Detail Gateway

This worker is the deliberately narrow bridge between the provider-neutral
MeshDetail API and a local ComfyUI 3D workflow. It runs only on loopback and
owns ComfyUI's raw `/prompt`, `/history`, `/queue`, `/interrupt`, and `/view`
calls. The surrounding API and Cube-Bauhaus client never receive a ComfyUI node
graph, checkpoint name, quantization mode, GPU selection, or filesystem path.

It implements `comfy-detail-gateway/v1`:

- `POST /v1/jobs` accepts multipart `source_mesh`, `condition_manifest`,
  `invocation`, and `workflow_manifest`, plus `Idempotency-Key`.
- `GET /v1/jobs/{job_id}` polls ComfyUI history and returns a bounded inline
  base64 GLB only after a configured Save-GLB-style node succeeds.
- `POST /v1/jobs/{job_id}/cancel` removes an identified pending prompt when
  supported, then forwards the required `/interrupt` call for running work.

The gateway persists idempotency/status records and its returned GLBs beneath
its own `data_dir`. It never exposes those local paths over HTTP.

## Configure and start

1. Start the separately installed ComfyUI process on `127.0.0.1:8188`.
2. Export the **API format** of one reviewed ComfyUI workflow. Keep its model,
   custom-node version, precision, and quantization choices inside that static
   workflow/deployment.
3. Copy [config.example.toml](config.example.toml) to an untracked local TOML,
   fill every `REPLACE` field, calculate the workflow JSON SHA-256, and ensure
   `comfy.input_dir` is the input directory shared with ComfyUI.
4. Start from the repository root in the WSL environment that has FastAPI and
   httpx installed. If the selected environment is the isolated ComfyUI one,
   install the small CPU-only gateway requirements first:

   ```bash
   python -m pip install -r workers/comfy_gateway/requirements.txt
   ```

   Then run:

   ```bash
   python -m workers.comfy_gateway --config /mnt/c/DEV/ai-detail-pipeline/workers/comfy_gateway/local.toml
   ```

   It rejects a non-loopback listener or Comfy URL at startup. The main detail
   API should then receive `MESHDETAIL_COMFY_LOCAL_URL=http://127.0.0.1:8190`;
   **not** ComfyUI's own port 8188.

## Workflow binding contract

The workflow file is SHA-256 pinned. A client-supplied `workflow_manifest` must
exactly match the configured manifest, and the only dynamic values inserted are
the configuration-listed bindings:

- `source_mesh_filename` and `condition_manifest_filename`: relative files
  staged below ComfyUI's `input/meshdetail/<gateway-job-id>/` directory;
- `prompt`, `seed`, and `quality_profile`;
- `condition_json` or one top-level `condition.<field>`.

No binding can select a model, checkpoint, quantization, endpoint, or GPU.
The output node/key must return a standard Comfy file descriptor for a `.glb`
in ComfyUI's `output` directory. The worker downloads it through `/view`,
enforces the configured byte cap while streaming, verifies its GLB header and
declared length, and returns inline base64. The main MeshDetail service still
performs the full geometry/placement validation.

## Current conditioning limitation

This gateway is **not yet an activated Cube-selection-to-Hunyuan workflow**.
The proven Cube handoff is a selected GLB plus prompt. Native Hunyuan3D-2mv is
image/multiview conditioned; it does not natively consume that selected GLB.
Until we pin either a mesh-conditioned Comfy workflow or a local render stage
that turns the selected GLB into reviewed conditioning images, leave
`require_source_mesh_binding = true`. The gateway will reject a workflow that
would silently ignore the selected mesh with
`workflow_not_mesh_conditioned` rather than generate an unconstrained object.

That renderer/conditioning stage is the remaining integration work; it is not
safe to imply it works just because ComfyUI itself can create a standalone
image-to-3D asset.

## Tests

The focused tests use a mocked raw ComfyUI HTTP service; they neither install
ComfyUI nor load a model:

```powershell
.\.venv\Scripts\python.exe -m pytest workers\comfy_gateway\tests -q
```
