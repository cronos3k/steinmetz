# ComfyUI Gateway Provider

## Status

The control-plane adapter is implemented and tested with mocked submission, queue/running
polling, cancellation forwarding, bounded artifact handling, and durable progress events.
It does **not** install ComfyUI, custom nodes, a workflow, a checkpoint, or a quantized
model. It also does not contact any worker until an operator copies the inactive example
configuration and supplies a gateway URL in the API process environment.

The active configuration remains the verified TRELLIS setup. See
[config.comfyui-gateway.example.toml](../config.comfyui-gateway.example.toml).

## Boundary

```text
Cube/editor -> local detail API -> ComfyUI adapter -> versioned gateway -> ComfyUI /prompt
```

The adapter deliberately does not call ComfyUI's raw mutable `/prompt` API. A gateway
installed beside a pinned ComfyUI deployment owns workflow JSON, custom nodes,
model/checkpoint revisions, quantization, GPU assignment, and native queue mechanics.
The editor continues to submit only a canonical mesh/detail request. The configuration-only
`workflow_manifest` identifies an immutable gateway workflow build and participates in
the provider manifest/cache identity.

## Gateway protocol: `comfy-detail-gateway/v1`

All job paths are derived from the configured base URL; the adapter never follows a
gateway-provided artifact URL or filesystem path.

| Operation | Endpoint | Behavior |
| --- | --- | --- |
| Submit | `POST /v1/jobs` | Receive multipart `source_mesh`, `condition_manifest`, `invocation`, and `workflow_manifest`; return `gateway_api`, opaque `job_id`, and `queued`/`running`. Honor `Idempotency-Key`. |
| Poll | `GET /v1/jobs/{id}` | Return `queued`, `running`, `succeeded`, `failed`, or `cancelled`. A success has an inline canonical result with `mesh_glb_base64`. |
| Cancel | `POST /v1/jobs/{id}/cancel` | Remove queued work or signal running workflow cancellation. It must be idempotent. |

Successful polling returns this shape:

```json
{
  "gateway_api": "comfy-detail-gateway/v1",
  "job_id": "gateway-job-opaque-id",
  "status": "succeeded",
  "result": {
    "provider_result_api": "detail-provider-result/v1",
    "mesh_glb_base64": "<base64-glb>",
    "adherence_mode": "direct_mesh",
    "model_version": "immutable-worker-or-workflow-build"
  }
}
```

The local API records `provider_submitted` and changed `provider_status` values as normal
job events. During polling a local cancel is forwarded to the gateway, then becomes the
existing local `cancelled` state.

## Artifact and trust boundaries

- The gateway receives immutable source/condition bytes and the canonical invocation, not
  local artifact paths or editor project paths.
- Results must be bounded inline base64 GLB data, never a filesystem path, arbitrary URL,
  or archive. The adapter bounds HTTP and decoded result sizes first.
- The existing pipeline still validates GLB structure, renderable geometry, unbaked node
  transforms, triangle budget, source envelope, and placement before registering output.
- `allowed_provider_options` is empty by default. Never allow a request to choose a
  checkpoint, model, quantization profile, endpoint, or GPU.
- Local providers accept only loopback HTTP(S). Remote providers require `egress = true`,
  `devices = ["remote"]`, `routing.mode = "allow_remote"`, and HTTPS. Tokens stay only in
  the API process environment.

## Safe activation sequence

1. Run ComfyUI and its custom 3D workflow in a separate environment from TRELLIS.
2. Pin the gateway/workflow manifest and measure a tiny GLB's real VRAM use on the 3090.
3. Run the gateway on loopback, copy the example config to an untracked file, and set
   `MESHDETAIL_COMFY_LOCAL_URL` only for the API process.
4. Verify valid output plus queued and running cancellation before larger jobs.
5. For the German fleet, use the separate remote provider only after VPN, host identity,
   TLS/authentication, worker GPU inventory, and remote cancellation have been verified.

The API lease serializes jobs it submits, but it cannot unload an independently resident
ComfyUI process. A local gateway must release/offload its heavyweight model after a job or
retain an explicit reservation that prevents another local model from starting. Do not run
a resident ComfyUI workflow and TRELLIS concurrently on the 3090.

The current local detail service has one durable job runner. The adapter's asynchronous
polling/cancellation protocol does not itself fan out multiple local jobs to a remote GPU
fleet. Add a separately tested bounded-concurrency scheduler before attempting parallel
fleet submission; keep the gateway's own per-GPU queue and cancellation rules authoritative.

## Deployment license guardrail

Hunyuan3D 2/2.1's published license excludes use in the EU, UK, and South Korea. Do not
put it behind the German remote gateway or use it as the fleet default. If separately
approved for the current location, keep any Hunyuan experiment LA-local; use an
independently validated EU-permitted provider such as a separately tested TRELLIS.2
workflow for the German fleet. The adapter itself stays model-agnostic.
