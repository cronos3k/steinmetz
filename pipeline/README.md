# Steinmetz — AI Mesh-Detailing Pipeline

**Steinmetz** (German: *stonemason* — the craftsman who turns a rough-hewn block into
carved ornament) is the project name, chosen 2026-07-19. Package/module identifiers
(`ai_detail_pipeline`, the `meshdetail` CLI) keep their current names until a
deliberate rename; new public-facing artifacts should use Steinmetz. A naming
conflict screen found no software/tool collision in the 3D/games/AI space; the bare
`steinmetz` npm name and GitHub handle are taken, so prefer a distinct org handle
(e.g. `steinmetz-3d`) and reserve the free PyPI/crates.io names early.

Local-first orchestration for this interaction:

```text
normalized Cube-Bauhaus selection (GLB) + prompt
  -> durable job + reusable condition package
  -> replaceable geometry provider
  -> GLB/envelope validation + provenance bundle
  -> placement transform back into the editor world
```

The control plane is implemented in this repository. It deliberately does **not** bundle
a heavyweight 3D model: every model lives in its own environment and connects through a
stable provider contract. A local TRELLIS worker, a ComfyUI workflow wrapper, or an
approved proprietary hackathon model can therefore be substituted without changing the
editor API.

## What runs today

- FastAPI job service with content-addressed local artifact storage and SQLite metadata.
- Async asset upload, submit, poll, cancel, events, provider discovery, and download APIs.
- `passthrough` provider: deterministic no-model baseline that proves jobs, validation,
  cache, placement, and provenance end-to-end.
- GPU-aware scheduler: one exclusive CUDA model lease at a time; CPU remains available
  for lightweight work.
- Isolated subprocess/HTTP adapters and a real, API-verified TRELLIS-variant worker in a
  separate Linux environment; the 3090 workload stays one checkpoint at a time.
- Opt-in ComfyUI gateway adapter with mocked queue/poll/cancel coverage. It keeps raw
  Comfy workflows, custom nodes, and model choices behind a versioned worker boundary;
  see [docs/COMFYUI_GATEWAY.md](docs/COMFYUI_GATEWAY.md).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
[docs/PROVIDER_CONTRACT.md](docs/PROVIDER_CONTRACT.md), and
[docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md). The pinned runtime and measured end-to-end
benchmark are in [docs/VERIFIED_LOCAL_DEPLOYMENT.md](docs/VERIFIED_LOCAL_DEPLOYMENT.md).

## Quick start

```powershell
Copy-Item config.example.toml config.toml
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\meshdetail.exe --config config.toml --host 127.0.0.1 --port 8090
```

Open `http://127.0.0.1:8090/docs` for the live API. The default `passthrough` provider
needs no checkpoint download or GPU allocation.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Intentional model boundaries

- **Original TRELLIS** is the first geometry-detail experiment because its upstream API
  exposes a mesh-plus-text variant operation. Its worker is
  [workers/trellis_variant_worker.py](workers/trellis_variant_worker.py).
- **TRELLIS.2** is a separate image-to-3D / mesh-plus-image-PBR-texturing provider, not
  a drop-in mesh-plus-text detail provider.
- A proprietary model is opt-in: its adapter is marked `egress = true`, needs
  `routing.mode = "allow_remote"`, and receives only the canonical provider payload.
- Hunyuan3D 2.1 is not configured: its published license excludes EU use. See
  [docs/MODEL_DECISIONS.md](docs/MODEL_DECISIONS.md).

The original briefing and its corrected implementation notes remain in
[DESIGN.md](DESIGN.md).
