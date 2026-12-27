# Generate Windows winget multi-file manifests (schema 1.6.0) from Packaging/winget/*.template.
# Actual submission to microsoft/winget-pkgs is scheduled for v1.0.0.
# Keep this script pure ASCII so Windows PowerShell 5.1 (CP932/ANSI default) parses it cleanly.

[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [string]$Version,
  [string]$Sha256 = "",
  [string]$Sha256File = "",
  [string]$Repository = "mitsuharu/amatsubame",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($OutDir)) {
  $OutDir = Join-Path $RepoRoot "dist\winget"
}

$CleanVersion = $Version -replace '^v', ''
if ($CleanVersion -notmatch '^\d+\.\d+\.\d+$') {
  throw "Version must be in X.Y.Z or vX.Y.Z format (got '$Version')."
}
$Tag = "v$CleanVersion"
$AssetName = "amatsubame-$Tag-windows-x86_64.zip"

if ([string]::IsNullOrWhiteSpace($Sha256)) {
  if ([string]::IsNullOrWhiteSpace($Sha256File) -or -not (Test-Path -LiteralPath $Sha256File)) {
    throw "Provide -Sha256 or an existing -Sha256File (SHA256SUMS.txt)."
  }
  foreach ($line in Get-Content -LiteralPath $Sha256File) {
    if ($line -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$') {
      $file = Split-Path -Leaf $Matches[2]
      if ($file -eq $AssetName) {
        $Sha256 = $Matches[1].ToUpperInvariant()
        break
      }
    }
  }
}

$Sha256Upper = $Sha256.Trim().ToUpperInvariant()
if ($Sha256Upper -notmatch '^[0-9A-F]{64}$') {
  throw "Could not resolve a valid 64-hex SHA-256 for $AssetName (got '$Sha256Upper')."
}

$PackageId = "mitsuharu.amatsubame"
$TemplateDir = Join-Path $RepoRoot "Packaging\winget"
$ManifestDir = Join-Path $OutDir "manifests\m\mitsuharu\amatsubame\$CleanVersion"
New-Item -ItemType Directory -Force -Path $ManifestDir | Out-Null

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$mapping = @(
  @{ Template = "version.yaml.template"; Output = "$PackageId.yaml" },
  @{ Template = "installer.yaml.template"; Output = "$PackageId.installer.yaml" },
  @{ Template = "locale.en-US.yaml.template"; Output = "$PackageId.locale.en-US.yaml" },
  @{ Template = "locale.ja-JP.yaml.template"; Output = "$PackageId.locale.ja-JP.yaml" }
)

foreach ($entry in $mapping) {
  $srcPath = Join-Path $TemplateDir $entry.Template
  if (-not (Test-Path -LiteralPath $srcPath)) {
    throw "Missing winget template: $srcPath"
  }
  $raw = [System.IO.File]::ReadAllText($srcPath, $utf8NoBom)
  $rendered = $raw.Replace("{{VERSION}}", $CleanVersion).Replace("{{SHA256}}", $Sha256Upper).Replace("{{REPOSITORY}}", $Repository)
  $rendered = $rendered -replace "`r`n", "`n"
  [System.IO.File]::WriteAllText((Join-Path $ManifestDir $entry.Output), $rendered, $utf8NoBom)
}

Write-Host "Generated winget manifests in: $ManifestDir"
