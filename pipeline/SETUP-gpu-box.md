# GPU-box setup (Linux, RTX 3090 / A6000)

> **Historical briefing only:** this file predates the implemented local pipeline and
> contains superseded model/VRAM assumptions (including TRELLIS.2 and Hunyuan guidance).
> Use [docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md),
> [docs/VERIFIED_LOCAL_DEPLOYMENT.md](docs/VERIFIED_LOCAL_DEPLOYMENT.md), and
> [docs/MODEL_DECISIONS.md](docs/MODEL_DECISIONS.md) for the authoritative WSL 3090
> setup. The verified service is API-based and provider-neutral, not the `/generate`
> prototype described below.

Concrete steps to prepare the `/generate` service host. Adjust CUDA channel to the
driver on the box (`nvidia-smi` shows the max supported CUDA).

## 0. Prereqs
```bash
nvidia-smi                       # confirm driver + GPU + VRAM
sudo apt-get install -y git build-essential
# Blender (headless) for mesh render/export:
sudo apt-get install -y blender    # or use a portable build
```

## 1. Environment (conda/mamba — recommended over bare venv)
```bash
# install miniforge if needed, then:
mamba create -n meshdetail python=3.11 -y
mamba activate meshdetail
```

## 2. PyTorch (CUDA) — pick the channel matching the driver
```bash
# example: CUDA 12.4 build
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Service + mesh deps
```bash
pip install fastapi "uvicorn[standard]" trimesh xatlas pymeshlab numpy pillow
```

## 4. Model (choose one to prototype first — start with shape-conditioned)
- TRELLIS 2: clone the official repo, follow its install (it has custom CUDA ops —
  build them inside this conda env so they link against the right CUDA).
- Hunyuan3D-2.1: clone `Tencent-Hunyuan/Hunyuan3D-2.1`, install its requirements,
  download weights.

> Do the standalone `/generate` prototype (DESIGN.md §10/§11) BEFORE wiring the editor.

## 5. Run the service (once written)
```bash
mamba activate meshdetail
uvicorn generate_service:app --host 0.0.0.0 --port 8090
# health check from another machine on the VPN:
#   curl http://<gpu-box>:8090/health
```

## 6. Reaching the box
`srvm` (192.168.1.234) had SSH port 22 closed at handoff. On that box:
```bash
sudo systemctl enable --now ssh      # or sshd
sudo ufw allow 22/tcp                 # if a firewall is active
sudo ss -tlnp | grep :22              # confirm it is listening
```
Then from a client: `ssh gregor@srvm`.
