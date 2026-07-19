# Safe, read-only-ish probe of the Tripo3D cloud API used by the "tripo"
# provider adapter. It performs exactly two kinds of requests:
#   1. GET  v2 /user/balance              (free, informational)
#   2. POST v3 /generation/multiview-to-model with an EMPTY body, which is
#      always rejected with a free HTTP 400 whose message enumerates the
#      currently allowed model values. No task is ever created and nothing
#      billable can happen.
# The API key is read from C:\kv\tripoapikey.txt and is never printed.

[CmdletBinding()]
param(
    [string]$KeyFile = "C:\kv\tripoapikey.txt"
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not (Test-Path $KeyFile)) {
    Write-Error "Key file not found: $KeyFile"
    exit 1
}
$key = (Get-Content $KeyFile -Raw).Trim()
if (-not $key) {
    Write-Error "Key file is empty: $KeyFile"
    exit 1
}
$headers = @{ Authorization = "Bearer $key" }

Write-Host "== Tripo v2 balance =="
try {
    $balance = Invoke-RestMethod -Method Get -Headers $headers `
        -Uri "https://api.tripo3d.ai/v2/openapi/user/balance"
    Write-Host ("   code={0} balance={1} frozen={2}" -f $balance.code, $balance.data.balance, $balance.data.frozen)
} catch {
    Write-Host "   balance request failed: $($_.Exception.Message)"
}

Write-Host "== Tripo v3 allowed multiview models (free 400 probe, no task created) =="
try {
    Invoke-RestMethod -Method Post -Headers $headers -ContentType "application/json" `
        -Body "{}" -Uri "https://openapi.tripo3d.ai/v3/generation/multiview-to-model" | Out-Null
    Write-Host "   unexpected: empty body was accepted (API contract changed?)"
} catch {
    $detail = $null
    try {
        if ($_.ErrorDetails -and $_.ErrorDetails.Message) {
            $detail = $_.ErrorDetails.Message | ConvertFrom-Json
        } else {
            $stream = $_.Exception.Response.GetResponseStream()
            $stream.Position = 0
            $reader = New-Object System.IO.StreamReader($stream)
            $detail = ($reader.ReadToEnd() | ConvertFrom-Json)
        }
    } catch {}
    if ($null -ne $detail -and $detail.message) {
        Write-Host ("   code={0} message={1}" -f $detail.code, $detail.message)
        if ($detail.message -match "allowed values:\s*(.+)$") {
            Write-Host ("   allowed models: {0}" -f $Matches[1])
        }
    } else {
        Write-Host "   probe failed without a readable error body: $($_.Exception.Message)"
    }
}
