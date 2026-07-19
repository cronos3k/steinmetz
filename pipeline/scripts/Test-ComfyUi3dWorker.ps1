[CmdletBinding()]
param(
    [string]$ConfigPath = (Join-Path $PSScriptRoot "..\\config.comfyui-3d-worker.local.psd1"),
    [int]$TimeoutSec = 5
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "ComfyUi3dWorker.Common.ps1")

if ($TimeoutSec -lt 1 -or $TimeoutSec -gt 60) {
    throw "TimeoutSec must be between 1 and 60."
}

$config = Get-ComfyUi3dConfig -ConfigPath $ConfigPath
Assert-ComfyUi3dLoopbackListener -Config $config
$baseUri = Get-ComfyUi3dBaseUri -Config $config
$systemStats = Invoke-RestMethod -Method Get -Uri "$baseUri/system_stats" -TimeoutSec $TimeoutSec
if ($null -eq $systemStats) {
    throw "ComfyUI /system_stats returned no data."
}

[pscustomobject]@{
    status = "ok"
    endpoint = $baseUri
    loopback_only = $true
    system_stats = $systemStats
}
