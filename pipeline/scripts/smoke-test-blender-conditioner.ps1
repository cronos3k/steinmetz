[CmdletBinding()]
param(
    [string]$BlenderExe = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe',
    [string]$RunDirectory,
    [ValidateRange(64, 2048)]
    [int]$Resolution = 256
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $BlenderExe -PathType Leaf)) {
    throw "Blender executable was not found: $BlenderExe"
}

$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$conditioner = Join-Path $repositoryRoot 'workers\conditioners\blender_multiview_conditioner.py'
$fixtureGenerator = Join-Path $repositoryRoot 'workers\conditioners\create_fixture_glb.py'
if (-not (Test-Path -LiteralPath $conditioner -PathType Leaf)) { throw "Missing conditioner: $conditioner" }
if (-not (Test-Path -LiteralPath $fixtureGenerator -PathType Leaf)) { throw "Missing fixture generator: $fixtureGenerator" }

if ([string]::IsNullOrWhiteSpace($RunDirectory)) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $RunDirectory = Join-Path $repositoryRoot ("artifacts\blender-conditioner-smoke-$stamp")
}
$RunDirectory = [System.IO.Path]::GetFullPath($RunDirectory)
if (Test-Path -LiteralPath $RunDirectory) {
    throw "Refusing to reuse existing run directory: $RunDirectory"
}
New-Item -ItemType Directory -Path $RunDirectory | Out-Null

$source = Join-Path $RunDirectory 'fixture-asymmetric.glb'
$conditions = Join-Path $RunDirectory 'conditions'

& $BlenderExe --background --factory-startup --python $fixtureGenerator -- --output $source
if ($LASTEXITCODE -ne 0) { throw "Fixture generation failed with exit code $LASTEXITCODE" }

& $BlenderExe --background --factory-startup --python $conditioner -- --source $source --output $conditions --resolution $Resolution
if ($LASTEXITCODE -ne 0) { throw "Conditioner failed with exit code $LASTEXITCODE" }

$manifestPath = Join-Path $conditions 'condition-manifest.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) { throw "Condition manifest missing: $manifestPath" }
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
$expectedViews = @('front', 'rear', 'left', 'right', 'top', 'bottom')
if (@($manifest.views).Count -ne $expectedViews.Count) { throw 'Manifest does not contain six views.' }
for ($index = 0; $index -lt $expectedViews.Count; $index++) {
    $view = $manifest.views[$index]
    if ($view.name -ne $expectedViews[$index]) { throw "Unexpected view at index ${index}: $($view.name)" }
    $imagePath = Join-Path $conditions $view.filename
    if (-not (Test-Path -LiteralPath $imagePath -PathType Leaf)) { throw "Missing rendered image: $imagePath" }
    $hash = (Get-FileHash -LiteralPath $imagePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $view.sha256) { throw "SHA-256 mismatch for $($view.filename)" }
}

Write-Host "Blender conditioner smoke test passed."
Write-Host "Run directory: $RunDirectory"
Write-Host "Manifest: $manifestPath"
