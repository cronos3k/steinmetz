[CmdletBinding()]
param(
    [string]$ConfigPath = (Join-Path $PSScriptRoot "..\\config.comfyui-3d-worker.local.psd1"),
    [switch]$Foreground,
    [int]$StartupTimeoutSec = 45
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "ComfyUi3dWorker.Common.ps1")

if ($StartupTimeoutSec -lt 5 -or $StartupTimeoutSec -gt 300) {
    throw "StartupTimeoutSec must be between 5 and 300."
}

$config = Get-ComfyUi3dConfig -ConfigPath $ConfigPath
$commit = Assert-ComfyUi3dSource -Config $config
$manifest = Assert-ComfyUi3dWorkflowManifest -Config $config -RequireModelArtifacts
$venvPython = Get-ComfyUi3dVenvPython -Config $config
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    throw "ComfyUI venv is missing: $venvPython. Run Initialize-ComfyUi3dWorker.ps1 first."
}

try {
    Assert-ComfyUi3dLoopbackListener -Config $config
    throw "ComfyUI port $($config.Port) is already listening. Refusing to attach to or replace an existing process."
}
catch {
    if ($_.Exception.Message -notmatch "No listener exists") {
        throw
    }
}

# This does not stop TRELLIS or another application. It fails closed until the current
# CUDA owner has completed and unloaded its model.
Assert-ComfyUi3dMeshDetailIdle -Config $config
Assert-ComfyUi3dGpuIdle -Config $config

$arguments = @(
    "main.py",
    "--listen", $config.BindHost,
    "--port", ([string]$config.Port),
    "--cuda-device", ([string]$config.GpuIndex),
    "--force-fp16",
    "--disable-auto-launch",
    "--disable-api-nodes"
)
if ($config.ContainsKey("AdditionalLaunchArguments")) {
    $arguments += @($config.AdditionalLaunchArguments)
}

if ($Foreground) {
    Write-Host "Starting local-only ComfyUI in the foreground at $(Get-ComfyUi3dBaseUri -Config $config)"
    & $venvPython @arguments
    exit $LASTEXITCODE
}

New-Item -ItemType Directory -Path $config.RuntimeDirectory -Force | Out-Null
$standardOutput = Join-Path $config.RuntimeDirectory "comfyui-3d.stdout.log"
$standardError = Join-Path $config.RuntimeDirectory "comfyui-3d.stderr.log"
$process = Start-Process -FilePath $venvPython -ArgumentList $arguments -WorkingDirectory $config.ComfyUiRoot -RedirectStandardOutput $standardOutput -RedirectStandardError $standardError -WindowStyle Hidden -PassThru
Write-ComfyUi3dRuntimeRecord -Config $config -ProcessId $process.Id -Commit $commit

$deadline = [DateTime]::UtcNow.AddSeconds($StartupTimeoutSec)
$started = $false
while ([DateTime]::UtcNow -lt $deadline) {
    Start-Sleep -Milliseconds 750
    if ($process.HasExited) {
        throw "ComfyUI exited during startup (exit code $($process.ExitCode)). See $standardError"
    }
    try {
        & (Join-Path $PSScriptRoot "Test-ComfyUi3dWorker.ps1") -ConfigPath $config.ConfigPath -TimeoutSec 3 | Out-Null
        $started = $true
        break
    }
    catch {
        # The listener can legitimately need several seconds while Python imports ComfyUI.
    }
}

if (-not $started) {
    throw "ComfyUI did not become healthy within $StartupTimeoutSec seconds. Process $($process.Id) was left running for diagnosis; see $standardOutput and $standardError."
}

Write-Host "ComfyUI 3D worker is healthy on $(Get-ComfyUi3dBaseUri -Config $config) (PID $($process.Id))."
Write-Host "Pinned workflow: $($manifest.WorkflowPath)"
Write-Host "Before starting TRELLIS, run Unload-ComfyUi3dWorker.ps1 and verify the configured free-VRAM threshold."
