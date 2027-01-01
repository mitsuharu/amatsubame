# Build a Windows MSIX package for Microsoft Store (Full-Trust + AppExecutionAlias).
# Keep this script pure ASCII so Windows PowerShell 5.1 (CP932/ANSI default) parses it cleanly.

[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [string]$Tag,
  [string]$Archive = "",
  [string]$SourceDir = "",
  [string]$OutDir = "",
  [string]$PackageName = "mitsuharu.amatsubame",
  [string]$Publisher = "CN=00000000-0000-0000-0000-000000000000",
  [string]$PublisherDisplayName = "Mitsuharu Emoto",
  [string]$Arch = "x64",
  [switch]$StageOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($OutDir)) {
  $OutDir = Join-Path $RepoRoot "dist"
}

if ($Tag -notmatch '^v(\d+)\.(\d+)\.(\d+)$') {
  throw "Tag must be in vX.Y.Z format (got: '$Tag')"
}
$CleanVersion = "$($Matches[1]).$($Matches[2]).$($Matches[3])"
$MsixVersion = "$CleanVersion.0"

if ([string]::IsNullOrWhiteSpace($Archive) -and [string]::IsNullOrWhiteSpace($SourceDir)) {
  throw "Provide either -Archive <windows.zip> or -SourceDir <dir>."
}

function Resolve-MakeAppxPath {
  $cmd = Get-Command "makeappx.exe" -ErrorAction SilentlyContinue
  if ($cmd) {
    return $cmd.Source
  }
  $kitsRoot = "C:\Program Files (x86)\Windows Kits\10\bin"
  if (Test-Path $kitsRoot) {
    $candidates = Get-ChildItem -Path $kitsRoot -Directory -ErrorAction SilentlyContinue |
      Sort-Object Name -Descending
    foreach ($verDir in $candidates) {
      foreach ($sub in @("x64", "arm64", "x86")) {
        $probe = Join-Path $verDir.FullName "$sub\makeappx.exe"
        if (Test-Path $probe) {
          return $probe
        }
      }
    }
  }
  return ""
}

function New-ResizedPng {
  param(
    [string]$SourcePng,
    [string]$DestPng,
    [int]$Width,
    [int]$Height,
    [string]$BackgroundHex = ""
  )
  try {
    Add-Type -AssemblyName System.Drawing -ErrorAction Stop
    $srcImg = [System.Drawing.Image]::FromFile($SourcePng)
    try {
      $bmp = New-Object System.Drawing.Bitmap($Width, $Height, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
      try {
        $gfx = [System.Drawing.Graphics]::FromImage($bmp)
        try {
          $gfx.CompositingQuality = [System.Drawing.Drawing2D.CompositingQuality]::HighQuality
          $gfx.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
          $gfx.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::HighQuality
          if (-not [string]::IsNullOrWhiteSpace($BackgroundHex)) {
            $bg = [System.Drawing.ColorTranslator]::FromHtml($BackgroundHex)
            $gfx.Clear($bg)
          } else {
            $gfx.Clear([System.Drawing.Color]::Transparent)
          }
          $scale = [Math]::Min($Width / [double]$srcImg.Width, $Height / [double]$srcImg.Height)
          $drawW = [int][Math]::Round($srcImg.Width * $scale)
          $drawH = [int][Math]::Round($srcImg.Height * $scale)
          $drawX = [int][Math]::Floor(($Width - $drawW) / 2.0)
          $drawY = [int][Math]::Floor(($Height - $drawH) / 2.0)
          $gfx.DrawImage($srcImg, $drawX, $drawY, $drawW, $drawH)
        } finally {
          $gfx.Dispose()
        }
        $bmp.Save($DestPng, [System.Drawing.Imaging.ImageFormat]::Png)
      } finally {
        $bmp.Dispose()
      }
    } finally {
      $srcImg.Dispose()
    }
  } catch {
    Copy-Item -Path $SourcePng -Destination $DestPng -Force
  }
}

$WorkDir = Join-Path ([IO.Path]::GetTempPath()) ("amatsubame-msix-" + [guid]::NewGuid().ToString("N"))
$StageDir = Join-Path $WorkDir "stage"
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

try {
  if (-not [string]::IsNullOrWhiteSpace($Archive)) {
    if (-not (Test-Path $Archive)) {
      throw "Archive not found: $Archive"
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($Archive, $StageDir)
  } else {
    if (-not (Test-Path $SourceDir)) {
      throw "SourceDir not found: $SourceDir"
    }
    Copy-Item -Path (Join-Path $SourceDir "*") -Destination $StageDir -Recurse -Force
  }

  $ExePath = Join-Path $StageDir "amatsubame.exe"
  if (-not (Test-Path $ExePath)) {
    throw "Payload does not contain amatsubame.exe in $StageDir"
  }

  $AssetsDir = Join-Path $StageDir "Assets"
  New-Item -ItemType Directory -Force -Path $AssetsDir | Out-Null
  $SourceIcon = Join-Path $RepoRoot "Assets\Icons\amatsubame-512.png"
  if (-not (Test-Path $SourceIcon)) {
    throw "Source icon not found: $SourceIcon"
  }

  New-ResizedPng -SourcePng $SourceIcon -DestPng (Join-Path $AssetsDir "StoreLogo.png") -Width 50 -Height 50
  New-ResizedPng -SourcePng $SourceIcon -DestPng (Join-Path $AssetsDir "Square44x44Logo.png") -Width 44 -Height 44
  New-ResizedPng -SourcePng $SourceIcon -DestPng (Join-Path $AssetsDir "Square150x150Logo.png") -Width 150 -Height 150
  New-ResizedPng -SourcePng $SourceIcon -DestPng (Join-Path $AssetsDir "Square310x310Logo.png") -Width 310 -Height 310
  New-ResizedPng -SourcePng $SourceIcon -DestPng (Join-Path $AssetsDir "Wide310x150Logo.png") -Width 310 -Height 150 -BackgroundHex "#0b0f17"

  $TemplatePath = Join-Path $RepoRoot "Packaging\msix\AppxManifest.xml.template"
  if (-not (Test-Path $TemplatePath)) {
    throw "MSIX template not found: $TemplatePath"
  }
  $ManifestXml = [System.IO.File]::ReadAllText($TemplatePath)
  $ManifestXml = $ManifestXml.Replace("{{PACKAGE_NAME}}", $PackageName)
  $ManifestXml = $ManifestXml.Replace("{{PUBLISHER}}", $Publisher)
  $ManifestXml = $ManifestXml.Replace("{{PUBLISHER_DISPLAY_NAME}}", $PublisherDisplayName)
  $ManifestXml = $ManifestXml.Replace("{{MSIX_VERSION}}", $MsixVersion)
  $ManifestXml = $ManifestXml.Replace("{{ARCH}}", $Arch)

  $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
  [System.IO.File]::WriteAllText((Join-Path $StageDir "AppxManifest.xml"), $ManifestXml, $Utf8NoBom)

  New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

  if ($StageOnly) {
    $StageOut = Join-Path $OutDir "amatsubame-$Tag-windows-$Arch-msix-stage"
    if (Test-Path $StageOut) {
      Remove-Item -LiteralPath $StageOut -Recurse -Force
    }
    Copy-Item -Path $StageDir -Destination $StageOut -Recurse -Force
    Write-Host "Staged Windows MSIX directory: $StageOut"
    return
  }

  $MakeAppx = Resolve-MakeAppxPath
  if ([string]::IsNullOrWhiteSpace($MakeAppx)) {
    throw "makeappx.exe not found. Install Windows 10/11 SDK or pass -StageOnly."
  }

  $ArchFileLabel = if ($Arch -eq "x64") { "x86_64" } else { $Arch }
  $MsixName = "amatsubame-$Tag-windows-$ArchFileLabel.msix"
  $MsixPath = Join-Path $OutDir $MsixName
  if (Test-Path $MsixPath) {
    Remove-Item -LiteralPath $MsixPath -Force
  }

  & $MakeAppx pack /v /o /d $StageDir /p $MsixPath
  if ($LASTEXITCODE -ne 0) {
    throw "makeappx.exe failed with exit code $LASTEXITCODE"
  }

  # Use .NET SHA256 directly instead of Get-FileHash so PowerShell 5.1 spawned from pwsh
  # works even when PSModulePath points to PowerShell 7 modules.
  $sha = [System.Security.Cryptography.SHA256]::Create()
  try {
    $stream = [System.IO.File]::OpenRead($MsixPath)
    try {
      $Hash = ([System.BitConverter]::ToString($sha.ComputeHash($stream)) -replace "-", "").ToLowerInvariant()
    } finally {
      $stream.Dispose()
    }
  } finally {
    $sha.Dispose()
  }
  $ShaLine = "$Hash  $MsixName"
  [System.IO.File]::WriteAllText((Join-Path $OutDir "$MsixName.sha256"), "$ShaLine`n", (New-Object System.Text.UTF8Encoding($false)))

  Write-Host "Built Windows MSIX package: $MsixPath"
  Write-Host $ShaLine
}
finally {
  if (Test-Path $WorkDir) {
    Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
  }
}
