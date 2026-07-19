[CmdletBinding()]
param(
    [string]$ConfigPath = (Join-Path $PSScriptRoot "..\\config.comfyui-3d-worker.local.psd1"),
    [switch]$StopServer
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "ComfyUi3dWorker.Common.ps1")

$config = Get-ComfyUi3dConfig -ConfigPath $ConfigPath
Assert-ComfyUi3dLoopbackListener -Config $config
Assert-ComfyUi3dQueueIdle -Config $config
$baseUri = Get-ComfyUi3dBaseUri -Config $config

# Native ComfyUI's /free endpoint requests both model unloading and allocator memory
# release. It is intentionally called only after the queue has been observed idle.
$body = @{ unload_models = $true; free_memory = $true } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Post -Uri "$baseUri/free" -ContentType "application/json" -Body $body -TimeoutSec 15 | Out-Null
Write-Host "Requested ComfyUI model unload and CUDA allocator release."

if ($StopServer) {
    $record = Get-ComfyUi3dRuntimeRecord -Config $config
    if ($null -eq $record) {
        throw "No script-owned ComfyUI runtime record exists. Refusing to terminate an unknown process."
    }
    $ownedProcess = Get-Process -Id ([int]$record.pid) -ErrorAction SilentlyContinue
    if ($null -eq $ownedProcess) {
        Remove-ComfyUi3dRuntimeRecord -Config $config
        Write-Host "The recorded ComfyUI process is already stopped."
    }
    else {
        $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $($record.pid)" -ErrorAction Stop
        $commandLine = [string]$processInfo.CommandLine
        if ($commandLine -notmatch [regex]::Escape($config.ComfyUiRoot) -or $commandLine -notmatch "main\.py") {
            throw "The recorded PID does not look like this script's ComfyUI process. Refusing to terminate it."
        }
        Stop-Process -Id ([int]$record.pid) -ErrorAction Stop
        Remove-ComfyUi3dRuntimeRecord -Config $config
        Write-Host "Stopped the script-owned ComfyUI server process (PID $($record.pid))."
    }
}

try {
    $gpu = Get-ComfyUi3dGpuMemory -Config $config
}
catch {
    Write-Warning "Could not verify free 3090 VRAM after unload: $($_.Exception.Message)"
    exit 0
}
if ($gpu.FreeMb -lt ([int]$config.MinimumFreeVramMb)) {
    $processLines = Get-ComfyUi3dGpuProcessLines
    $suffix = if ($processLines.Count -gt 0) { " Process table: $($processLines -join '; ')" } else { "" }
    Write-Warning "GPU $($gpu.Index) has only $($gpu.FreeMb) MiB free after unload, below the $($config.MinimumFreeVramMb) MiB sequential-ownership threshold.$suffix Do not start TRELLIS yet. Use -StopServer only for the script-owned ComfyUI process."
}
else {
    Write-Host "GPU $($gpu.Index) has $($gpu.FreeMb) MiB free and meets the sequential-ownership threshold for the next worker."
}
