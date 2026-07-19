<#
.SYNOPSIS
    Runs a small, fully local smoke test of gaussian-splat-pbr-materials.

.DESCRIPTION
    The test synthesizes one 32x32 aligned RGB/UV capture pair, then invokes the
    installed pbr-surface CLI twice:

      1. bake-captures --no-ai
      2. atlas --no-ai

    It never contacts an AI endpoint, downloads a checkpoint, or uses a source
    asset.  Every generated artifact remains under this workspace's artifacts
    directory.  The checks deliberately validate the fixture, the UV projection,
    output dimensions, masks, PBR map content, and the output manifest.

    The Gaussian-PBR repository is AGPL-3.0-or-later and remains a separately
    invoked provider; this script does not copy any of its code into this project.

.EXAMPLE
    .\scripts\smoke-test-gaussian-pbr.ps1 -Clean
#>

[CmdletBinding()]
param(
    [string]$RepoPath = 'C:\DEV\gaussian-splat-pbr-materials',
    [string]$OutputRoot,
    [switch]$Clean
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

function Assert-Condition {
    param(
        [Parameter(Mandatory)]
        [bool]$Condition,

        [Parameter(Mandatory)]
        [string]$Message
    )

    if (-not $Condition) {
        throw $Message
    }
}

function Assert-File {
    param(
        [Parameter(Mandatory)]
        [string]$Path,

        [Parameter(Mandatory)]
        [string]$Description
    )

    Assert-Condition -Condition (Test-Path -LiteralPath $Path -PathType Leaf) `
        -Message "Missing ${Description}: $Path"
}

function Assert-PngDimensions {
    param(
        [Parameter(Mandatory)]
        [string]$Path,

        [Parameter(Mandatory)]
        [int]$Width,

        [Parameter(Mandatory)]
        [int]$Height
    )

    Assert-File -Path $Path -Description 'PNG output'
    $bitmap = [System.Drawing.Bitmap]::new($Path)
    try {
        Assert-Condition -Condition ($bitmap.Width -eq $Width -and $bitmap.Height -eq $Height) `
            -Message "Unexpected PNG dimensions for $Path; expected ${Width}x${Height}, got $($bitmap.Width)x$($bitmap.Height)."
    }
    finally {
        $bitmap.Dispose()
    }
}

function Get-ChannelRange {
    param(
        [Parameter(Mandatory)]
        [string]$Path
    )

    $bitmap = [System.Drawing.Bitmap]::new($Path)
    try {
        $minR = 255; $minG = 255; $minB = 255
        $maxR = 0; $maxG = 0; $maxB = 0
        for ($y = 0; $y -lt $bitmap.Height; $y++) {
            for ($x = 0; $x -lt $bitmap.Width; $x++) {
                $pixel = $bitmap.GetPixel($x, $y)
                $minR = [Math]::Min($minR, $pixel.R); $maxR = [Math]::Max($maxR, $pixel.R)
                $minG = [Math]::Min($minG, $pixel.G); $maxG = [Math]::Max($maxG, $pixel.G)
                $minB = [Math]::Min($minB, $pixel.B); $maxB = [Math]::Max($maxB, $pixel.B)
            }
        }

        return [pscustomobject]@{
            MinR = $minR; MaxR = $maxR
            MinG = $minG; MaxG = $maxG
            MinB = $minB; MaxB = $maxB
        }
    }
    finally {
        $bitmap.Dispose()
    }
}

function Assert-SyntheticCapturePair {
    param(
        [Parameter(Mandatory)]
        [string]$ColorPath,

        [Parameter(Mandatory)]
        [string]$UvPath
    )

    Assert-PngDimensions -Path $ColorPath -Width 32 -Height 32
    Assert-PngDimensions -Path $UvPath -Width 32 -Height 32
    $colorBitmap = [System.Drawing.Bitmap]::new($ColorPath)
    $uvBitmap = [System.Drawing.Bitmap]::new($UvPath)
    try {
        for ($y = 0; $y -lt 32; $y++) {
            for ($x = 0; $x -lt 32; $x++) {
                $expectedR = [int](($x * 17 + $y * 3) % 256)
                $expectedG = [int](($x * 5 + $y * 11) % 256)
                $expectedB = [int](($x * 13 + $y * 7) % 256)
                $color = $colorBitmap.GetPixel($x, $y)
                Assert-Condition -Condition (
                    $color.A -eq 255 -and $color.R -eq $expectedR -and
                    $color.G -eq $expectedG -and $color.B -eq $expectedB
                ) -Message "Synthetic color capture is not deterministic at ($x, $y)."

                # pbr-surface reads UV from R/G in 0..255 and validity from alpha.
                $expectedU = [int][Math]::Round((255.0 * $x) / 31.0)
                $expectedV = [int][Math]::Round((255.0 * $y) / 31.0)
                $uv = $uvBitmap.GetPixel($x, $y)
                Assert-Condition -Condition (
                    $uv.A -eq 255 -and $uv.R -eq $expectedU -and
                    $uv.G -eq $expectedV -and $uv.B -eq 0
                ) -Message "Synthetic UV capture is not deterministic at ($x, $y)."
            }
        }
    }
    finally {
        $uvBitmap.Dispose()
        $colorBitmap.Dispose()
    }
}

function Assert-BakedAlbedoMatchesFixture {
    param(
        [Parameter(Mandatory)]
        [string]$Path
    )

    Assert-PngDimensions -Path $Path -Width 32 -Height 32
    $bitmap = [System.Drawing.Bitmap]::new($Path)
    try {
        for ($y = 0; $y -lt 32; $y++) {
            for ($x = 0; $x -lt 32; $x++) {
                $expectedR = [int](($x * 17 + $y * 3) % 256)
                $expectedG = [int](($x * 5 + $y * 11) % 256)
                $expectedB = [int](($x * 13 + $y * 7) % 256)
                $pixel = $bitmap.GetPixel($x, $y)
                Assert-Condition -Condition (
                    $pixel.R -eq $expectedR -and $pixel.G -eq $expectedG -and $pixel.B -eq $expectedB
                ) -Message "UV bake did not preserve the expected color at atlas texel ($x, $y)."
            }
        }
    }
    finally {
        $bitmap.Dispose()
    }
}

function Assert-FullWhiteMask {
    param(
        [Parameter(Mandatory)]
        [string]$Path,

        [Parameter(Mandatory)]
        [string]$Description
    )

    Assert-PngDimensions -Path $Path -Width 32 -Height 32
    $bitmap = [System.Drawing.Bitmap]::new($Path)
    try {
        for ($y = 0; $y -lt 32; $y++) {
            for ($x = 0; $x -lt 32; $x++) {
                $pixel = $bitmap.GetPixel($x, $y)
                Assert-Condition -Condition ($pixel.R -eq 255 -and $pixel.G -eq 255 -and $pixel.B -eq 255) `
                    -Message "$Description is not fully covered at ($x, $y)."
            }
        }
    }
    finally {
        $bitmap.Dispose()
    }
}

function New-SyntheticCapturePair {
    param(
        [Parameter(Mandatory)]
        [string]$ColorPath,

        [Parameter(Mandatory)]
        [string]$UvPath
    )

    $colorBitmap = [System.Drawing.Bitmap]::new(32, 32, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $uvBitmap = [System.Drawing.Bitmap]::new(32, 32, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    try {
        for ($y = 0; $y -lt 32; $y++) {
            for ($x = 0; $x -lt 32; $x++) {
                $r = [int](($x * 17 + $y * 3) % 256)
                $g = [int](($x * 5 + $y * 11) % 256)
                $b = [int](($x * 13 + $y * 7) % 256)
                $colorBitmap.SetPixel($x, $y, [System.Drawing.Color]::FromArgb(255, $r, $g, $b))

                $u = [int][Math]::Round((255.0 * $x) / 31.0)
                $v = [int][Math]::Round((255.0 * $y) / 31.0)
                $uvBitmap.SetPixel($x, $y, [System.Drawing.Color]::FromArgb(255, $u, $v, 0))
            }
        }

        $colorBitmap.Save($ColorPath, [System.Drawing.Imaging.ImageFormat]::Png)
        $uvBitmap.Save($UvPath, [System.Drawing.Imaging.ImageFormat]::Png)
    }
    finally {
        $uvBitmap.Dispose()
        $colorBitmap.Dispose()
    }
}

$workspaceRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$workspaceArtifactsRoot = [System.IO.Path]::GetFullPath((Join-Path $workspaceRoot 'artifacts'))
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $OutputRoot = Join-Path $workspaceArtifactsRoot 'gaussian-pbr-smoke'
}
$OutputRoot = [System.IO.Path]::GetFullPath($OutputRoot)
$allowedPrefix = $workspaceArtifactsRoot.TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar

Assert-Condition -Condition ($OutputRoot.StartsWith($allowedPrefix, [System.StringComparison]::OrdinalIgnoreCase)) `
    -Message "OutputRoot must be a child of this workspace's artifacts directory: $workspaceArtifactsRoot"

$RepoPath = [System.IO.Path]::GetFullPath($RepoPath)
$pbrSurface = Join-Path $RepoPath '.venv\Scripts\pbr-surface.exe'
Assert-Condition -Condition (Test-Path -LiteralPath $pbrSurface -PathType Leaf) `
    -Message "Gaussian-PBR CLI not found: $pbrSurface. Install only the repository's core Python dependencies before running this smoke test."

if (Test-Path -LiteralPath $OutputRoot) {
    if (-not $Clean) {
        throw "Smoke-test output already exists: $OutputRoot. Re-run with -Clean to remove only this artifact directory."
    }

    $existing = Get-Item -LiteralPath $OutputRoot -Force
    Assert-Condition -Condition (-not [bool]($existing.Attributes -band [System.IO.FileAttributes]::ReparsePoint)) `
        -Message "Refusing to remove a reparse-point output directory: $OutputRoot"
    Remove-Item -LiteralPath $OutputRoot -Recurse -Force
}

$captureDir = Join-Path $OutputRoot 'captures'
$atlasDir = Join-Path $OutputRoot 'pbr'
$bakedAlbedo = Join-Path $OutputRoot 'baked_albedo.png'
$bakedMask = Join-Path $OutputRoot 'baked_albedo_mask.png'
$colorCapture = Join-Path $captureDir 'synthetic_color.png'
$uvCapture = Join-Path $captureDir 'synthetic_uv.png'

New-Item -ItemType Directory -Path $captureDir -Force | Out-Null
New-SyntheticCapturePair -ColorPath $colorCapture -UvPath $uvCapture
Assert-SyntheticCapturePair -ColorPath $colorCapture -UvPath $uvCapture

Write-Host 'Baking deterministic 32x32 synthetic captures (no AI, no network)...'
& $pbrSurface bake-captures $captureDir `
    --output $bakedAlbedo `
    --mask-output $bakedMask `
    --size 32 `
    --color-suffix _color `
    --uv-suffix _uv `
    --dilate 0 `
    --no-ai
if ($LASTEXITCODE -ne 0) {
    throw "pbr-surface bake-captures failed with exit code $LASTEXITCODE."
}

Assert-BakedAlbedoMatchesFixture -Path $bakedAlbedo
Assert-FullWhiteMask -Path $bakedMask -Description 'Baked UV mask'

Write-Host 'Generating deterministic PBR maps from the baked atlas (no AI, no network)...'
& $pbrSurface atlas $bakedAlbedo `
    --mask $bakedMask `
    --output $atlasDir `
    --no-ai `
    --force `
    --write-mask `
    --dilate-padding 0
if ($LASTEXITCODE -ne 0) {
    throw "pbr-surface atlas failed with exit code $LASTEXITCODE."
}

$normalPath = Join-Path $atlasDir 'baked_albedo_n.png'
$heightPath = Join-Path $atlasDir 'baked_albedo_h.png'
$ormPath = Join-Path $atlasDir 'baked_albedo_orm.png'
$atlasMaskPath = Join-Path $atlasDir 'baked_albedo_mask.png'
$manifestPath = Join-Path $atlasDir '_surface_materials_manifest.json'

foreach ($path in @($normalPath, $heightPath, $ormPath, $atlasMaskPath)) {
    Assert-PngDimensions -Path $path -Width 32 -Height 32
}
Assert-FullWhiteMask -Path $atlasMaskPath -Description 'Atlas PBR mask'

$normalRange = Get-ChannelRange -Path $normalPath
Assert-Condition -Condition ($normalRange.MinB -ge 127 -and $normalRange.MaxB -gt 0) `
    -Message 'Normal map does not contain valid positive-Z tangent-space content.'

$heightRange = Get-ChannelRange -Path $heightPath
Assert-Condition -Condition ($heightRange.MaxR -gt $heightRange.MinR) `
    -Message 'Height map is unexpectedly constant for the non-uniform synthetic fixture.'

$ormRange = Get-ChannelRange -Path $ormPath
Assert-Condition -Condition ($ormRange.MaxR -gt 0 -and $ormRange.MaxG -gt 0) `
    -Message 'ORM map has no usable occlusion/roughness content.'

Assert-File -Path $manifestPath -Description 'surface-material manifest'
$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
$manifestEntry = $manifest.PSObject.Properties['baked_albedo.png']
Assert-Condition -Condition ($null -ne $manifestEntry -and -not [string]::IsNullOrWhiteSpace([string]$manifestEntry.Value.result.material)) `
    -Message 'Surface-material manifest is missing the baked atlas heuristic result.'

Write-Host "Gaussian-PBR smoke test passed. Artifacts: $OutputRoot"
