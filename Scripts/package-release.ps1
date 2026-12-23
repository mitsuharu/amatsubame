# Windows (x86_64) リリースアーカイブ（.zip）と SHA-256 チェックサムを生成する。
# Swift 未導入の Windows 環境でも動作するよう、amatsubame.exe・SPIR-V バンドル・アイコンに加え
# Swift ランタイム DLL 一式をアーカイブ直下へ同梱し、アンインストール用にマニフェストを記録する。

[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [string]$Tag,
  [Parameter(Mandatory = $true)]
  [string]$BinDir,
  [string]$OutDir = "",
  [string]$Commit = "",
  [string]$RuntimeDllDir = "",
  [string]$Arch = "x86_64"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ([string]::IsNullOrWhiteSpace($OutDir)) {
  $OutDir = Join-Path $RepoRoot "dist"
}

if ($Tag -notmatch '^v\d+\.\d+\.\d+$') {
  throw "Tag は vX.Y.Z 形式で指定してください（指定値: '$Tag'）"
}

$ExeSrc = Join-Path $BinDir "amatsubame.exe"
if (-not (Test-Path $ExeSrc)) {
  throw "ビルド済み amatsubame.exe が見つかりません: $ExeSrc"
}

if ([string]::IsNullOrWhiteSpace($Commit) -and (Test-Path (Join-Path $RepoRoot ".git"))) {
  $Commit = (& git -C $RepoRoot rev-parse HEAD 2>$null | Out-String).Trim()
}

function Resolve-SwiftRuntimeDllDir {
  param([string]$ExplicitDir)
  if (-not [string]::IsNullOrWhiteSpace($ExplicitDir)) {
    if (-not (Test-Path $ExplicitDir)) {
      throw "指定された RuntimeDllDir が存在しません: $ExplicitDir"
    }
    return $ExplicitDir
  }

  $candidates = New-Object System.Collections.Generic.List[string]
  # PATH 上に配置されている Swift ランタイム（gha-setup-swift や公式インストーラ）を優先探索する。
  foreach ($entry in ($env:Path -split ";")) {
    if ([string]::IsNullOrWhiteSpace($entry)) { continue }
    if ((Test-Path (Join-Path $entry "swiftCore.dll")) -and (Test-Path (Join-Path $entry "Foundation.dll"))) {
      $candidates.Add($entry)
    }
  }
  foreach ($root in @(
    (Join-Path $env:LOCALAPPDATA "Programs\Swift\Runtimes"),
    "C:\Program Files\Swift\Runtimes",
    "C:\Library\Developer\Runtimes"
  )) {
    if (-not (Test-Path $root)) { continue }
    $found = Get-ChildItem -Path $root -Recurse -Filter "swiftCore.dll" -ErrorAction SilentlyContinue |
      Sort-Object FullName -Descending |
      Select-Object -First 1
    if ($found) {
      $candidates.Add($found.DirectoryName)
    }
  }
  if ($candidates.Count -gt 0) {
    return $candidates[0]
  }
  return ""
}

$StageDir = Join-Path ([IO.Path]::GetTempPath()) ("amatsubame-pkg-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

try {
  Copy-Item -Path $ExeSrc -Destination (Join-Path $StageDir "amatsubame.exe") -Force

  if ($Commit -match '^[0-9a-f]{40}$') {
    Set-Content -LiteralPath (Join-Path $StageDir "amatsubame.commit") -Value $Commit -Encoding Ascii
  }

  foreach ($bundleName in @("amatsubame_AmatsubameVulkan.bundle", "amatsubame_AmatsubameVulkan.resources")) {
    $srcBundle = Join-Path $BinDir $bundleName
    if (Test-Path $srcBundle) {
      Copy-Item -Path $srcBundle -Destination (Join-Path $StageDir $bundleName) -Recurse -Force
    }
  }

  $srcIcon = Join-Path $RepoRoot "Assets\Icons\amatsubame.ico"
  if (Test-Path $srcIcon) {
    Copy-Item -Path $srcIcon -Destination (Join-Path $StageDir "amatsubame.ico") -Force
  }

  $dllSource = Resolve-SwiftRuntimeDllDir -ExplicitDir $RuntimeDllDir
  $bundledDllNames = New-Object System.Collections.Generic.List[string]
  if (-not [string]::IsNullOrWhiteSpace($dllSource)) {
    foreach ($dll in (Get-ChildItem -Path $dllSource -Filter "*.dll" -File)) {
      Copy-Item -Path $dll.FullName -Destination (Join-Path $StageDir $dll.Name) -Force
      $bundledDllNames.Add($dll.Name)
    }
  }
  if ($bundledDllNames.Count -gt 0) {
    Set-Content -LiteralPath (Join-Path $StageDir "amatsubame.runtime-dlls.txt") -Value ($bundledDllNames | Sort-Object -Unique) -Encoding UTF8
  }

  New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
  $ArchiveName = "amatsubame-$Tag-windows-$Arch.zip"
  $ArchivePath = Join-Path $OutDir $ArchiveName
  if (Test-Path $ArchivePath) { Remove-Item -LiteralPath $ArchivePath -Force }
  Compress-Archive -Path (Join-Path $StageDir "*") -DestinationPath $ArchivePath -CompressionLevel Optimal

  $Hash = (Get-FileHash -Path $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
  $ShaLine = "$Hash  $ArchiveName"
  $ShaPath = Join-Path $OutDir "$ArchiveName.sha256"
  Set-Content -LiteralPath $ShaPath -Value $ShaLine -Encoding Ascii

  Write-Host "Packaged Windows release archive: $ArchivePath"
  Write-Host $ShaLine
}
finally {
  if (Test-Path $StageDir) {
    Remove-Item -LiteralPath $StageDir -Recurse -Force -ErrorAction SilentlyContinue
  }
}
