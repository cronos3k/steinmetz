# Remote GPU Fleet Onboarding

This is a preparation checklist for the planned German VPN GPU fleet. It does not
configure a VPN, SSH host, endpoint, token, model, or GPU assignment. The active
local configuration remains `config.wsl.trellis.toml`.

Expected hardware is unverified until inventory: one A6000, four A5000s, two RTX
3090s, and one RTX 8000. Treat this as capacity planning only, not an allocation.

Hunyuan3D 2/2.1 is not eligible for the German/EU fleet under its published license,
which excludes EU, UK, and South Korea use. Keep any separately approved Hunyuan test
LA-local; choose and validate an EU-permitted provider (for example TRELLIS.2) before
adding it to the remote gateway.

## Local-side boundary

Use [config.remote-gpu-fleet.example.toml](../config.remote-gpu-fleet.example.toml)
only as a copied, untracked configuration after the VPN endpoint and host identity
have been independently verified. Its remote provider is deliberately not the
default pipeline.

The current HTTP adapter:

- requires `adapter = "http"`, `execution_kind = "http"`, `devices = ["remote"]`,
  and `egress = true`;
- requires the job to request `routing.mode = "allow_remote"`;
- reads `MESHDETAIL_DE_GPU_GATEWAY_URL` and `MESHDETAIL_DE_GPU_GATEWAY_TOKEN` only
  from the API process environment;
- posts multipart `source_mesh`, `condition_manifest`, and an `invocation` JSON
  string, then expects `detail-provider-result/v1` JSON with a base64 GLB;
- sees the fleet as one logical `remote` device. Per-GPU queuing therefore belongs
  to the remote gateway, not the local resource manager.

Never put the endpoint or token in TOML, a job request, the artifact store, logs,
or Git. Set them only in the shell/service-manager environment that starts the API.
The endpoint must be VPN-reachable and access-controlled; prefer HTTPS with a
verified certificate or mTLS. Review proxy behavior before enabling egress so
payloads cannot be diverted outside the approved network path.

Example request shape after a small asset has been uploaded:

```json
{
  "asset_id": "<local-content-addressed-GLB-id>",
  "prompt": "weathered sandstone arch with subtle chipped edges",
  "pipeline": "de_gpu_gateway",
  "routing": { "mode": "allow_remote" }
}
```

Do not use `provider_options` to select a checkpoint, model, GPU, or quantization.
Those are gateway-side, reviewed deployment settings.

## Inventory before any worker starts

After the user supplies the VPN profile and verifies the SSH host fingerprint out
of band, capture the following on the remote host and record it in the deployment
runbook (not in secrets):

```bash
nvidia-smi -L
nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv,noheader
nvidia-smi --query-gpu=uuid,compute_mode,pstate,temperature.gpu,power.limit --format=csv,noheader
nvcc --version || true
df -h
```

For each intended worker environment, also record the Python, PyTorch, CUDA runtime,
and model source/checkpoint hashes:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

Confirm free VRAM under expected display/other-workload conditions. Do not allocate
from model-name assumptions or GPU indices alone; use the UUID inventory.

## Worker and queue design

Run one heavyweight worker process per assigned GPU UUID and give it a dedicated,
pinned environment and checkpoint cache. Bind the UUID before launching the worker:

```bash
CUDA_VISIBLE_DEVICES=GPU-REPLACE-WITH-INVENTORIED-UUID \
  /opt/meshdetail/envs/trellis/bin/python /opt/meshdetail/gateway/worker.py
```

Inside that process the selected physical card becomes logical `cuda:0`; workers
should use `cuda`/`cuda:0`, not the original fleet index. In particular, the current
Gaussian-PBR FP16 path recognizes exactly `cuda`, so bind visibility first and pass
`--device cuda` rather than `--device cuda:1`.

The gateway must maintain the queue and resource accounting:

1. Map each worker ID to one GPU UUID, environment lock, model/checkpoint manifest,
   VRAM admission budget, and concurrency limit.
2. Start conservatively with one heavyweight request per worker/GPU. Increase
   concurrency only after measuring peak VRAM and cancellation recovery.
3. Keep incompatible runtimes (TRELLIS, Gaussian-PBR, ComfyUI/custom nodes, and
   experimental quantized variants) in separate environments and worker processes.
4. Keep checkpoint selection server-configured and allowlist any provider-specific
   controls. The local request stays model-neutral.
5. Persist a gateway job ID/idempotency key tied to the local invocation job ID so a
   retry cannot start duplicate expensive work.

## Cancellation expectation

Today the local HTTP adapter is synchronous: it sends one request and has no remote
cancel callback. A local `POST /v1/detail-jobs/{job_id}/cancel` records cancellation,
but an already submitted remote job may continue until the gateway response returns;
the local service then marks the local job cancelled. It cannot currently reclaim a
remote GPU immediately.

The opt-in `comfyui` adapter now implements that separately versioned async protocol
(`comfy-detail-gateway/v1`): it submits, polls, forwards cancellation, and records
gateway status changes. It is still inactive until a ComfyUI gateway is deployed and
the example configuration is copied. Generic `http` providers remain synchronous; do
not assume their multipart result contract supplies queued/running cancellation.

The current local detail service has one durable runner, so this adapter does not yet
submit multiple local jobs in parallel to fill the fleet. Before parallel dispatch, add a
reviewed bounded-concurrency scheduler that preserves cache identity, event ordering,
cancellation, and the local/remote routing gate.

## Safe bring-up sequence

1. Establish the supplied VPN connection and verify endpoint reachability only over
   that interface. Verify the SSH host fingerprint out of band before accepting it.
2. Complete the inventory above, choose a UUID-to-worker mapping, and create one
   pinned environment per model family.
3. Deploy the gateway bound to the VPN interface, with authentication and a queue;
   do not expose it publicly.
4. Copy the remote example config to an untracked path, replace only reviewed version
   placeholders, and set endpoint/token environment variables in the API process.
5. Run a tiny authenticated GLB through the remote pipeline. Verify the returned GLB,
   provenance, placement, and GPU release.
6. Test an invalid token, a `local_only` request (must be rejected for remote egress),
   a malformed result, a queued cancellation, and a running cancellation.
7. Add workers one at a time, measure VRAM/latency/output quality, then test bounded
   parallelism through the gateway queue.

Keep local artifact validation, caching, placement transforms, and editor interaction
on this machine. The gateway is a replaceable model-execution boundary, not a second
source of truth for project assets.
