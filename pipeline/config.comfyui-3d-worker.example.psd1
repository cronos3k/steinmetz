@{
    # Copy this to config.comfyui-3d-worker.local.psd1, replace the full Git SHA,
    # and keep the local copy untracked. This does not modify config.wsl.trellis.toml.
    Schema = "comfyui-3d-worker-config/v1"

    # The scripts refuse a partial clone, a mutable branch tip, or tracked source edits.
    ComfyUiRoot = "C:\\DEV\\ComfyUI"
    ExpectedCommit = "REPLACE_WITH_40_CHARACTER_COMFYUI_GIT_SHA"

    # User-scoped Python only; no admin installation is needed. Python 3.11 is a
    # conservative starting point for native 3D nodes on Windows.
    BootstrapPython = "py.exe"
    BootstrapPythonArguments = @("-3.11")
    VenvDirectory = "C:\\DEV\\ComfyUI\\.venv-3d"

    # Keep the ComfyUI process private to this machine. Do not replace 127.0.0.1
    # with a LAN address or 0.0.0.0.
    BindHost = "127.0.0.1"
    Port = 8188
    GpuIndex = 0
    # Windows WDDM can list desktop apps with N/A process memory, so use a total-free
    # VRAM admission threshold rather than requiring an empty process table. 22 GB
    # leaves room for display/Codex while rejecting a resident heavyweight model.
    MinimumFreeVramMb = 22000
    RuntimeDirectory = "C:\\DEV\\ai-detail-pipeline\\.runtime\\comfyui-3d"

    # The model-specific workflow stays independently pinned and hashed. Copy the
    # adjacent .example manifest to the path below after an operator exports the
    # native ComfyUI workflow JSON and manually stages verified model artifact(s).
    WorkflowManifest = "C:\\DEV\\ai-detail-pipeline\\workflows\\comfyui-3d\\hunyuan3d-2mv-turbo.local.manifest.json"

    # Hunyuan3D 2's published community license excludes EU/UK/South Korea. This
    # initial native Hunyuan3D-2mv Turbo profile is LA-local only, never the German
    # remote fleet. This string is an operator assertion, not location detection.
    DeploymentScope = "LA-local-only"

    # When this address is live, startup refuses an active/queued MeshDetail job.
    # Leave it blank only when that service is intentionally not part of the session.
    MeshDetailHealthUrl = "http://127.0.0.1:8092/v1/health"

    # ComfyUI currently documents its NVIDIA installation with this CUDA wheel index.
    # Replace the package strings with exact == pins after the first reviewed setup;
    # the initializer writes the resolved pip freeze to the ignored runtime lock.
    Torch = @{
        WheelIndex = "https://download.pytorch.org/whl/cu130"
        Packages = @("torch", "torchvision", "torchaudio")
    }

    # Add only audited native ComfyUI flags here. The start script always supplies
    # the loopback --listen/--port, --cuda-device, --force-fp16,
    # --disable-auto-launch, and --disable-api-nodes itself.
    AdditionalLaunchArguments = @()
}
