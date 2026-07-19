[CmdletBinding()]
param(
    [string]$ConfigPath = (Join-Path $PSScriptRoot "..\\config.comfyui-3d-worker.local.psd1"),
    [switch]$SkipTorch,
    [switch]$SkipRequirements
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "ComfyUi3dWorker.Common.ps1")

$config = Get-ComfyUi3dConfig -ConfigPath $ConfigPath
$commit = Assert-ComfyUi3dSource -Config $config

if (-not (Get-Command $config.BootstrapPython -ErrorAction SilentlyContinue)) {
    throw "BootstrapPython '$($config.BootstrapPython)' is not available on PATH. Install a user-scoped Python first; no administrator install is used."
}

$venvPython = Get-ComfyUi3dVenvPython -Config $config
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    Write-Host "Creating isolated venv: $($config.VenvDirectory)"
    & $config.BootstrapPython @($config.BootstrapPythonArguments) -m venv $config.VenvDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "Python venv creation failed."
    }
}

& $venvPython -m pip install --upgrade pip setuptools wheel
if ($LASTEXITCODE -ne 0) {
    throw "pip bootstrap failed."
}

if (-not $SkipTorch) {
    Write-Host "Installing CUDA PyTorch packages from $($config.Torch.WheelIndex)"
    & $venvPython -m pip install @($config.Torch.Packages) "--extra-index-url" $config.Torch.WheelIndex
    if ($LASTEXITCODE -ne 0) {
        throw "CUDA PyTorch installation failed."
    }
}

if (-not $SkipRequirements) {
    Write-Host "Installing pinned-checkout ComfyUI requirements (no model weights)."
    & $venvPython -m pip install -r (Join-Path $config.ComfyUiRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "ComfyUI requirements installation failed."
    }
}

& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) {
    throw "pip dependency validation failed."
}

$torchProbe = @'
import json
import torch
payload = {
    "torch": torch.__version__,
    "cuda_available": bool(torch.cuda.is_available()),
    "cuda_runtime": torch.version.cuda,
    "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "device_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
}
print(json.dumps(payload, sort_keys=True))
if not payload["cuda_available"]:
    raise SystemExit("CUDA is unavailable in the isolated ComfyUI venv")
'@
# Windows PowerShell 5.1 mangles embedded quotes when passing a multiline string
# to a native executable's -c argument, so the probe runs from a file instead.
New-Item -ItemType Directory -Path $config.RuntimeDirectory -Force | Out-Null
$torchProbeFile = Join-Path $config.RuntimeDirectory "torch-probe.py"
Set-Content -LiteralPath $torchProbeFile -Value $torchProbe -Encoding UTF8
$torchReport = & $venvPython $torchProbeFile
if ($LASTEXITCODE -ne 0) {
    throw "CUDA PyTorch validation failed."
}
$requirementsHash = (Get-FileHash -LiteralPath (Join-Path $config.ComfyUiRoot "requirements.txt") -Algorithm SHA256).Hash.ToLowerInvariant()
$freeze = @(& $venvPython -m pip freeze --all)
$lock = [pscustomobject]@{
    schema = "comfyui-3d-install-lock/v1"
    generated_at_utc = [DateTime]::UtcNow.ToString("o")
    comfyui_root = $config.ComfyUiRoot
    comfyui_commit = $commit
    requirements_sha256 = $requirementsHash
    torch_probe = ($torchReport -join "`n")
    pip_freeze = $freeze
    note = "This lock records Python packages only. Model weights and workflows are manually pinned in the separate workflow manifest."
}
$lockPath = Join-Path $config.RuntimeDirectory "comfyui-3d-install-lock.json"
$lock | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $lockPath -Encoding UTF8

Write-Host "ComfyUI 3D venv is ready. No checkpoint weights were downloaded."
Write-Host "Install lock: $lockPath"
Write-Host "Next: copy/pin the workflow manifest, manually stage and hash model artifacts, then run Start-ComfyUi3dWorker.ps1."
