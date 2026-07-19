Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

<#
.SYNOPSIS
Shared guardrails for the Windows-native, local-only ComfyUI 3D worker scripts.

.DESCRIPTION
These helpers deliberately do not clone ComfyUI or acquire any model weights.  They
require a complete, clean, pinned checkout before creating a venv beneath it.  The
worker is designed to take exclusive, sequential ownership of the local RTX 3090.
#>

function Resolve-ComfyUi3dPath {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [string]$Path,
        [string]$BasePath = $PSScriptRoot
    )

    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }

    return [System.IO.Path]::GetFullPath((Join-Path $BasePath $Path))
}

function Test-ComfyUi3dPlaceholder {
    [CmdletBinding()]
    param([AllowNull()][object]$Value)

    if ($null -eq $Value) {
        return $true
    }

    $text = [string]$Value
    return [string]::IsNullOrWhiteSpace($text) -or $text -match "(?i)(REPLACE_WITH|<[^>]+>|CHANGE_ME)"
}

function Get-ComfyUi3dConfig {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [string]$ConfigPath
    )

    $resolvedConfigPath = Resolve-ComfyUi3dPath -Path $ConfigPath
    if (-not (Test-Path -LiteralPath $resolvedConfigPath -PathType Leaf)) {
        throw "ComfyUI 3D worker configuration was not found: $resolvedConfigPath"
    }

    $config = Import-PowerShellDataFile -Path $resolvedConfigPath
    $requiredKeys = @(
        "Schema",
        "ComfyUiRoot",
        "ExpectedCommit",
        "BootstrapPython",
        "BootstrapPythonArguments",
        "VenvDirectory",
        "BindHost",
        "Port",
        "GpuIndex",
        "MinimumFreeVramMb",
        "RuntimeDirectory",
        "WorkflowManifest",
        "DeploymentScope",
        "Torch"
    )
    foreach ($key in $requiredKeys) {
        if (-not $config.ContainsKey($key)) {
            throw "ComfyUI 3D worker configuration is missing '$key': $resolvedConfigPath"
        }
    }

    if ($config.Schema -ne "comfyui-3d-worker-config/v1") {
        throw "Unsupported ComfyUI 3D worker configuration schema: $($config.Schema)"
    }
    if ($config.BindHost -ne "127.0.0.1") {
        throw "Refusing a non-loopback ComfyUI binding. BindHost must be 127.0.0.1."
    }
    if (([int]$config.Port) -lt 1 -or ([int]$config.Port) -gt 65535) {
        throw "ComfyUI 3D worker Port must be between 1 and 65535."
    }
    if (([int]$config.GpuIndex) -lt 0) {
        throw "ComfyUI 3D worker GpuIndex must be zero or greater."
    }
    if (([int]$config.MinimumFreeVramMb) -lt 1) {
        throw "MinimumFreeVramMb must be a positive integer."
    }
    if ($config.DeploymentScope -ne "LA-local-only") {
        throw "This worker template is restricted to DeploymentScope = 'LA-local-only'."
    }

    $expectedCommit = [string]$config.ExpectedCommit
    if ($expectedCommit -notmatch "^[0-9a-fA-F]{40}$") {
        throw "ExpectedCommit must be a full, immutable 40-character ComfyUI Git SHA."
    }

    foreach ($pathKey in @("ComfyUiRoot", "VenvDirectory", "RuntimeDirectory", "WorkflowManifest")) {
        if (Test-ComfyUi3dPlaceholder -Value $config[$pathKey]) {
            throw "ComfyUI 3D worker configuration still has a placeholder for $pathKey."
        }
        $config[$pathKey] = Resolve-ComfyUi3dPath -Path ([string]$config[$pathKey]) -BasePath (Split-Path -Parent $resolvedConfigPath)
    }
    if (Test-ComfyUi3dPlaceholder -Value $config.BootstrapPython) {
        throw "ComfyUI 3D worker configuration still has a placeholder for BootstrapPython."
    }
    if (-not ($config.BootstrapPythonArguments -is [System.Array])) {
        throw "BootstrapPythonArguments must be an array."
    }
    if (-not ($config.Torch -is [System.Collections.IDictionary])) {
        throw "Torch must be a PowerShell data-file hashtable."
    }
    foreach ($torchKey in @("Packages", "WheelIndex")) {
        if (-not $config.Torch.Contains($torchKey)) {
            throw "Torch configuration is missing '$torchKey'."
        }
    }
    if (-not ($config.Torch.Packages -is [System.Array]) -or $config.Torch.Packages.Count -eq 0) {
        throw "Torch.Packages must be a non-empty array."
    }
    if (Test-ComfyUi3dPlaceholder -Value $config.Torch.WheelIndex) {
        throw "Torch.WheelIndex must be a concrete CUDA wheel index URL."
    }
    if ($config.ContainsKey("AdditionalLaunchArguments")) {
        if (-not ($config.AdditionalLaunchArguments -is [System.Array])) {
            throw "AdditionalLaunchArguments must be an array when provided."
        }
        $reservedOptions = @(
            "--listen",
            "--port",
            "--cuda-device",
            "--default-device",
            "--force-fp16",
            "--force-fp32",
            "--bf16-unet",
            "--fp16-unet",
            "--fp8_e4m3fn-unet",
            "--fp8_e5m2-unet",
            "--fp8_e8m0fnu-unet",
            "--fp8_e4m3fn-text-enc",
            "--fp8_e5m2-text-enc",
            "--supports-fp8-compute",
            "--models-directory",
            "--base-directory",
            "--enable-cors-header",
            "--disable-api-nodes"
        )
        foreach ($argument in $config.AdditionalLaunchArguments) {
            if (-not ($argument -is [string])) {
                throw "AdditionalLaunchArguments must contain only strings."
            }
            foreach ($reservedOption in $reservedOptions) {
                if ($argument -eq $reservedOption -or $argument.StartsWith("$reservedOption=")) {
                    throw "AdditionalLaunchArguments must not override worker-owned option $reservedOption."
                }
            }
        }
    }

    $config["ExpectedCommit"] = $expectedCommit.ToLowerInvariant()
    $config["ConfigPath"] = $resolvedConfigPath
    return $config
}

function Assert-ComfyUi3dSource {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    $root = $Config.ComfyUiRoot
    if (-not (Test-Path -LiteralPath $root -PathType Container)) {
        throw "ComfyUI source is absent at $root. Clone it separately, then pin its full commit. This script will not create or clone that directory."
    }

    $gitDirectory = Join-Path $root ".git"
    if (-not (Test-Path -LiteralPath $gitDirectory -PathType Container)) {
        throw "ComfyUI source at $root is not a Git checkout; a pinned checkout is required."
    }
    $cloneLocks = @(Get-ChildItem -LiteralPath $gitDirectory -Recurse -File -Filter "*.lock" -ErrorAction SilentlyContinue)
    if ($cloneLocks.Count -gt 0) {
        throw "ComfyUI clone/update appears to be in progress ($($cloneLocks[0].FullName)). Wait for it to finish; no venv will be created."
    }

    foreach ($requiredFile in @("main.py", "requirements.txt")) {
        if (-not (Test-Path -LiteralPath (Join-Path $root $requiredFile) -PathType Leaf)) {
            throw "ComfyUI checkout at $root is incomplete (missing $requiredFile). Wait for clone/update completion; no venv will be created."
        }
    }

    $git = Get-Command git -ErrorAction SilentlyContinue
    if ($null -eq $git) {
        throw "Git is required to verify the ComfyUI source pin."
    }
    $actualCommitOutput = @(& $git.Source -C $root rev-parse --verify HEAD 2>$null)
    if ($LASTEXITCODE -ne 0 -or $actualCommitOutput.Count -eq 0) {
        throw "ComfyUI checkout at $root has no valid HEAD yet. Wait for clone completion; no venv will be created."
    }
    $actualCommit = ([string]$actualCommitOutput[0]).Trim()
    if ($actualCommit -notmatch "^[0-9a-fA-F]{40}$") {
        throw "ComfyUI checkout at $root has no valid full HEAD yet. Wait for clone completion; no venv will be created."
    }
    if ($actualCommit.ToLowerInvariant() -ne $Config.ExpectedCommit) {
        throw "ComfyUI HEAD $actualCommit does not match ExpectedCommit $($Config.ExpectedCommit). Pin the checkout explicitly before setup."
    }

    $trackedChanges = @(& $git.Source -C $root status --porcelain --untracked-files=no 2>$null)
    if ($LASTEXITCODE -ne 0) {
        throw "Could not verify the cleanliness of ComfyUI source at $root."
    }
    if ($trackedChanges.Count -gt 0) {
        throw "ComfyUI checkout has tracked local changes. Commit/stash them or use a clean pinned worktree before setup."
    }

    return $actualCommit.ToLowerInvariant()
}

function Get-ComfyUi3dVenvPython {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    return Join-Path $Config.VenvDirectory "Scripts\\python.exe"
}

function Get-ComfyUi3dBaseUri {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    return "http://{0}:{1}" -f $Config.BindHost, ([int]$Config.Port)
}

function Get-ComfyUi3dJsonProperty {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [object]$Object,
        [Parameter(Mandatory)]
        [string]$Name,
        [Parameter(Mandatory)]
        [string]$Context
    )

    $property = $Object.PSObject.Properties[$Name]
    if ($null -eq $property -or $null -eq $property.Value) {
        throw "$Context is missing '$Name'."
    }
    return $property.Value
}

function Assert-ComfyUi3dWorkflowManifest {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config,
        [switch]$RequireModelArtifacts
    )

    $manifestPath = $Config.WorkflowManifest
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        throw "Workflow manifest was not found: $manifestPath"
    }
    try {
        $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    }
    catch {
        throw "Workflow manifest is not valid JSON: $manifestPath. $($_.Exception.Message)"
    }

    if ((Get-ComfyUi3dJsonProperty -Object $manifest -Name "schema" -Context "Workflow manifest") -ne "comfyui-3d-workflow-manifest/v1") {
        throw "Workflow manifest schema is unsupported: $manifestPath"
    }
    $comfy = Get-ComfyUi3dJsonProperty -Object $manifest -Name "comfyui" -Context "Workflow manifest"
    $manifestCommit = [string](Get-ComfyUi3dJsonProperty -Object $comfy -Name "commit" -Context "Workflow manifest.comfyui")
    if ($manifestCommit.ToLowerInvariant() -ne $Config.ExpectedCommit) {
        throw "Workflow manifest ComfyUI commit must match ExpectedCommit."
    }
    $scope = [string](Get-ComfyUi3dJsonProperty -Object $manifest -Name "deployment_scope" -Context "Workflow manifest")
    if ($scope -ne "LA-local-only" -or $scope -ne $Config.DeploymentScope) {
        throw "Workflow manifest deployment scope must be LA-local-only and match the worker configuration."
    }

    $runtime = Get-ComfyUi3dJsonProperty -Object $manifest -Name "runtime" -Context "Workflow manifest"
    $precision = [string](Get-ComfyUi3dJsonProperty -Object $runtime -Name "precision" -Context "Workflow manifest.runtime")
    $fp8 = [string](Get-ComfyUi3dJsonProperty -Object $runtime -Name "fp8" -Context "Workflow manifest.runtime")
    if ($precision -ne "fp16" -or $fp8 -ne "disabled_on_ampere") {
        throw "This RTX 3090/Ampere worker is FP16-only by default; FP8 must remain disabled_on_ampere."
    }

    $workflow = Get-ComfyUi3dJsonProperty -Object $manifest -Name "workflow" -Context "Workflow manifest"
    $workflowPath = [string](Get-ComfyUi3dJsonProperty -Object $workflow -Name "path" -Context "Workflow manifest.workflow")
    $workflowHash = [string](Get-ComfyUi3dJsonProperty -Object $workflow -Name "sha256" -Context "Workflow manifest.workflow")
    if ((Test-ComfyUi3dPlaceholder -Value $workflowPath) -or (Test-ComfyUi3dPlaceholder -Value $workflowHash)) {
        throw "Workflow manifest has unpinned workflow path/hash placeholders."
    }
    $resolvedWorkflowPath = Resolve-ComfyUi3dPath -Path $workflowPath -BasePath (Split-Path -Parent $manifestPath)
    if (-not (Test-Path -LiteralPath $resolvedWorkflowPath -PathType Leaf)) {
        throw "Pinned ComfyUI workflow JSON was not found: $resolvedWorkflowPath"
    }
    $actualWorkflowHash = (Get-FileHash -LiteralPath $resolvedWorkflowPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualWorkflowHash -ne $workflowHash.ToLowerInvariant()) {
        throw "Pinned ComfyUI workflow hash does not match the manifest: $resolvedWorkflowPath"
    }

    if ($RequireModelArtifacts) {
        $model = Get-ComfyUi3dJsonProperty -Object $manifest -Name "model" -Context "Workflow manifest"
        $artifacts = @(Get-ComfyUi3dJsonProperty -Object $model -Name "artifacts" -Context "Workflow manifest.model")
        if ($artifacts.Count -eq 0) {
            throw "Workflow manifest must list every manually installed model artifact."
        }
        foreach ($artifact in $artifacts) {
            $relativePath = [string](Get-ComfyUi3dJsonProperty -Object $artifact -Name "relative_path" -Context "Workflow model artifact")
            $expectedHash = [string](Get-ComfyUi3dJsonProperty -Object $artifact -Name "sha256" -Context "Workflow model artifact")
            if ((Test-ComfyUi3dPlaceholder -Value $relativePath) -or (Test-ComfyUi3dPlaceholder -Value $expectedHash)) {
                throw "Workflow model artifact has an unpinned path/hash placeholder."
            }
            $artifactPath = Join-Path $Config.ComfyUiRoot $relativePath
            if (-not (Test-Path -LiteralPath $artifactPath -PathType Leaf)) {
                throw "Pinned model artifact is missing: $artifactPath. This script will not download weights."
            }
            $actualHash = (Get-FileHash -LiteralPath $artifactPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualHash -ne $expectedHash.ToLowerInvariant()) {
                throw "Model artifact hash does not match its manifest: $artifactPath"
            }
        }
    }

    return [pscustomobject]@{
        ManifestPath = $manifestPath
        WorkflowPath = $resolvedWorkflowPath
        WorkflowSha256 = $actualWorkflowHash
        ModelFamily = [string](Get-ComfyUi3dJsonProperty -Object (Get-ComfyUi3dJsonProperty -Object $manifest -Name "model" -Context "Workflow manifest") -Name "family" -Context "Workflow manifest.model")
    }
}

function Get-ComfyUi3dRuntimeRecordPath {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    return Join-Path $Config.RuntimeDirectory "comfyui-3d-worker.json"
}

function Write-ComfyUi3dRuntimeRecord {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config,
        [Parameter(Mandatory)]
        [int]$ProcessId,
        [Parameter(Mandatory)]
        [string]$Commit
    )

    New-Item -ItemType Directory -Path $Config.RuntimeDirectory -Force | Out-Null
    [pscustomobject]@{
        schema = "comfyui-3d-runtime/v1"
        pid = $ProcessId
        started_at_utc = [DateTime]::UtcNow.ToString("o")
        comfyui_root = $Config.ComfyUiRoot
        expected_commit = $Commit
        bind_host = $Config.BindHost
        port = [int]$Config.Port
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Get-ComfyUi3dRuntimeRecordPath -Config $Config) -Encoding UTF8
}

function Get-ComfyUi3dRuntimeRecord {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    $recordPath = Get-ComfyUi3dRuntimeRecordPath -Config $Config
    if (-not (Test-Path -LiteralPath $recordPath -PathType Leaf)) {
        return $null
    }
    try {
        return (Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json)
    }
    catch {
        throw "ComfyUI runtime record is corrupt: $recordPath. $($_.Exception.Message)"
    }
}

function Remove-ComfyUi3dRuntimeRecord {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    $recordPath = Get-ComfyUi3dRuntimeRecordPath -Config $Config
    if (Test-Path -LiteralPath $recordPath -PathType Leaf) {
        Remove-Item -LiteralPath $recordPath -Force
    }
}

function Get-ComfyUi3dGpuMemory {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($null -eq $nvidiaSmi) {
        throw "nvidia-smi is required to enforce the one-heavy-model-at-a-time RTX 3090 rule."
    }
    $rows = @(& $nvidiaSmi.Source "--id=$($Config.GpuIndex)" "--query-gpu=index,name,memory.total,memory.free,memory.used" "--format=csv,noheader,nounits" 2>$null | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($LASTEXITCODE -ne 0 -or $rows.Count -ne 1) {
        throw "nvidia-smi could not query GPU index $($Config.GpuIndex)."
    }
    $fields = @($rows[0] -split "," | ForEach-Object { $_.Trim() })
    if ($fields.Count -ne 5) {
        throw "nvidia-smi returned an unexpected GPU-memory row: $($rows[0])"
    }
    try {
        return [pscustomobject]@{
            Index = [int]$fields[0]
            Name = $fields[1]
            TotalMb = [int]$fields[2]
            FreeMb = [int]$fields[3]
            UsedMb = [int]$fields[4]
        }
    }
    catch {
        throw "nvidia-smi returned non-numeric GPU memory values: $($rows[0])"
    }
}

function Get-ComfyUi3dGpuProcessLines {
    [CmdletBinding()]
    param()

    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($null -eq $nvidiaSmi) {
        return @()
    }
    $lines = @(& $nvidiaSmi.Source "--query-compute-apps=pid,process_name,used_memory" "--format=csv,noheader,nounits" 2>$null | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($LASTEXITCODE -ne 0) {
        return @()
    }
    return $lines
}

function Assert-ComfyUi3dGpuIdle {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    $gpu = Get-ComfyUi3dGpuMemory -Config $Config
    if ($gpu.FreeMb -lt ([int]$Config.MinimumFreeVramMb)) {
        $diagnosticProcesses = Get-ComfyUi3dGpuProcessLines
        $suffix = if ($diagnosticProcesses.Count -gt 0) { " Active process table: $($diagnosticProcesses -join '; ')" } else { "" }
        throw "Refusing to start ComfyUI: GPU $($gpu.Index) has $($gpu.FreeMb) MiB free, below the required $($Config.MinimumFreeVramMb) MiB sequential-ownership threshold.$suffix"
    }
}

function Assert-ComfyUi3dMeshDetailIdle {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    if (-not $Config.ContainsKey("MeshDetailHealthUrl") -or [string]::IsNullOrWhiteSpace([string]$Config.MeshDetailHealthUrl)) {
        return
    }
    try {
        $health = Invoke-RestMethod -Method Get -Uri $Config.MeshDetailHealthUrl -TimeoutSec 3
    }
    catch {
        Write-Warning "Could not query MeshDetail health at $($Config.MeshDetailHealthUrl). NVIDIA process ownership will still be checked."
        return
    }

    $hasActiveLease = $health.PSObject.Properties.Name -contains "active_lease" -and $null -ne $health.active_lease
    $hasQueue = $health.PSObject.Properties.Name -contains "queue_depth" -and [int]$health.queue_depth -gt 0
    if ($hasActiveLease -or $hasQueue) {
        throw "MeshDetail reports an active GPU lease or queued work. Do not start ComfyUI until it is idle."
    }
}

function Get-ComfyUi3dQueue {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config,
        [int]$TimeoutSec = 5
    )

    return Invoke-RestMethod -Method Get -Uri "$(Get-ComfyUi3dBaseUri -Config $Config)/queue" -TimeoutSec $TimeoutSec
}

function Assert-ComfyUi3dQueueIdle {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    $queue = Get-ComfyUi3dQueue -Config $Config
    $running = if ($queue.PSObject.Properties.Name -contains "queue_running") { @($queue.queue_running).Count } else { 0 }
    $pending = if ($queue.PSObject.Properties.Name -contains "queue_pending") { @($queue.queue_pending).Count } else { 0 }
    if ($running -gt 0 -or $pending -gt 0) {
        throw "ComfyUI queue is not idle (running=$running, pending=$pending). It will not be unloaded or stopped."
    }
}

function Assert-ComfyUi3dLoopbackListener {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)]
        [hashtable]$Config
    )

    try {
        $listeners = @(Get-NetTCPConnection -State Listen -LocalPort ([int]$Config.Port) -ErrorAction Stop)
    }
    catch {
        if ($_.Exception.Message -match "No matching MSFT_NetTCPConnection") {
            throw "No listener exists on expected ComfyUI port $($Config.Port)."
        }
        throw "Could not inspect listeners for ComfyUI port $($Config.Port): $($_.Exception.Message)"
    }
    if ($listeners.Count -eq 0) {
        throw "No listener exists on expected ComfyUI port $($Config.Port)."
    }
    $nonLoopback = @($listeners | Where-Object { $_.LocalAddress -notin @("127.0.0.1", "::1") })
    if ($nonLoopback.Count -gt 0) {
        $addresses = ($nonLoopback | ForEach-Object { $_.LocalAddress }) -join ", "
        throw "ComfyUI is exposed beyond loopback on port $($Config.Port): $addresses"
    }
}
