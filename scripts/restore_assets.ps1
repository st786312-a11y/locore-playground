param(
    [string]$AssetDirectory = (Join-Path $PSScriptRoot "..\release-assets")
)

$ErrorActionPreference = "Stop"
$assetPath = (Resolve-Path -LiteralPath $AssetDirectory).Path
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$manifest = Join-Path $assetPath "SHA256SUMS.txt"
if (-not (Test-Path -LiteralPath $manifest)) {
    throw "Missing SHA256SUMS.txt in $assetPath"
}

foreach ($line in Get-Content -LiteralPath $manifest) {
    if ($line -notmatch '^([0-9a-f]{64})\s+(.+)$') {
        throw "Invalid checksum manifest line: $line"
    }
    $expected = $Matches[1]
    $name = $Matches[2].Trim()
    $archive = Join-Path $assetPath $name
    if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) {
        throw "Missing release asset: $archive"
    }
    $actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "Checksum mismatch: $name"
    }
}

$archives = Get-ChildItem -LiteralPath $assetPath -Filter "locore-assets-*.tar" -File | Sort-Object Name
if (-not $archives) {
    throw "No locore-assets tar archives found in $assetPath"
}
foreach ($archive in $archives) {
    Write-Host "Extracting $($archive.Name)..."
    tar -xf $archive.FullName -C $projectRoot
    if ($LASTEXITCODE -ne 0) {
        throw "Extraction failed for $($archive.Name)"
    }
}
Write-Host "Assets verified and extracted."
