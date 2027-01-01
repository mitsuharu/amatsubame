# Build a Windows graphical installer (Inno Setup .exe) from the packaged Windows ZIP or directory.
# Keep this script pure ASCII so Windows PowerShell 5.1 (CP932/ANSI default) parses it cleanly.

[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [string]$Tag,
  [string]$Archive = "",
  [string]$SourceDir = "",
  [string]$OutDir = "",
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
$ArchLabel = if ($Arch -eq "x64") { "x86_64" } else { $Arch }

if ([string]::IsNullOrWhiteSpace($Archive) -and [string]::IsNullOrWhiteSpace($SourceDir)) {
  throw "Provide either -Archive <windows.zip> or -SourceDir <dir>."
}

function Resolve-InnoSetupCompiler {
  $cmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
  if ($cmd) {
    return $cmd.Source
  }
  $candidates = @(
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
  )
  if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
    $candidates += (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
  }
  foreach ($probe in $candidates) {
    if (Test-Path -LiteralPath $probe) {
      return $probe
    }
  }
  return ""
}

$WorkDir = Join-Path ([IO.Path]::GetTempPath()) ("amatsubame-setup-" + [guid]::NewGuid().ToString("N"))
$PayloadDir = Join-Path $WorkDir "payload"
New-Item -ItemType Directory -Force -Path $PayloadDir | Out-Null

try {
  if (-not [string]::IsNullOrWhiteSpace($Archive)) {
    if (-not (Test-Path -LiteralPath $Archive)) {
      throw "Archive not found: $Archive"
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($Archive, $PayloadDir)
  } else {
    if (-not (Test-Path -LiteralPath $SourceDir)) {
      throw "SourceDir not found: $SourceDir"
    }
    Copy-Item -Path (Join-Path $SourceDir "*") -Destination $PayloadDir -Recurse -Force
  }

  $ExePath = Join-Path $PayloadDir "amatsubame.exe"
  if (-not (Test-Path -LiteralPath $ExePath)) {
    throw "Payload does not contain amatsubame.exe in $PayloadDir"
  }

  $IconPath = Join-Path $PayloadDir "amatsubame.ico"
  if (-not (Test-Path -LiteralPath $IconPath)) {
    $RepoIcon = Join-Path $RepoRoot "Assets\Icons\amatsubame.ico"
    if (-not (Test-Path -LiteralPath $RepoIcon)) {
      throw "Icon not found: $RepoIcon"
    }
    Copy-Item -LiteralPath $RepoIcon -Destination $IconPath -Force
  }

  $TemplatePath = Join-Path $RepoRoot "Packaging\windows\amatsubame.iss.template"
  if (-not (Test-Path -LiteralPath $TemplatePath)) {
    throw "Inno Setup template not found: $TemplatePath"
  }

  $IsccPath = Resolve-InnoSetupCompiler
  $HasJapaneseIsl = $false
  if (-not [string]::IsNullOrWhiteSpace($IsccPath)) {
    $IsccDir = Split-Path -Parent $IsccPath
    $HasJapaneseIsl = Test-Path -LiteralPath (Join-Path $IsccDir "Languages\Japanese.isl")
  } elseif ($StageOnly) {
    $HasJapaneseIsl = $true
  }

  $LanguagesLines = New-Object System.Collections.Generic.List[string]
  if ($HasJapaneseIsl) {
    $LanguagesLines.Add('Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"')
  }
  $LanguagesLines.Add('Name: "english"; MessagesFile: "compiler:Default.isl"')
  $LanguagesBlock = $LanguagesLines -join "`r`n"

  $JapaneseCustomMessages = ""
  if ($HasJapaneseIsl) {
    # Use Unicode code points so this script stays pure ASCII and works under PowerShell 5.1.
    $jpPathDesc = "amatsubame " + [string]([char]0x3092) + [string]([char]0x30E6) + [string]([char]0x30FC) + [string]([char]0x30B6) + [string]([char]0x30FC) + " PATH " + [string]([char]0x306B) + [string]([char]0x8FFD) + [string]([char]0x52A0) + [string]([char]0xFF08) + "PowerShell / " + [string]([char]0x30BF) + [string]([char]0x30FC) + [string]([char]0x30DF) + [string]([char]0x30CA) + [string]([char]0x30EB) + [string]([char]0x304B) + [string]([char]0x3089) + " amatsubame " + [string]([char]0x30B3) + [string]([char]0x30DE) + [string]([char]0x30F3) + [string]([char]0x30C9) + [string]([char]0x3092) + [string]([char]0x5229) + [string]([char]0x7528) + [string]([char]0x53EF) + [string]([char]0x80FD) + [string]([char]0xFF09)
    $jpDesktopDesc = [string]([char]0x30C7) + [string]([char]0x30B9) + [string]([char]0x30AF) + [string]([char]0x30C8) + [string]([char]0x30C3) + [string]([char]0x30D7) + [string]([char]0x306B) + [string]([char]0x30B7) + [string]([char]0x30E7) + [string]([char]0x30FC) + [string]([char]0x30C8) + [string]([char]0x30AB) + [string]([char]0x30C3) + [string]([char]0x30C8) + [string]([char]0x3092) + [string]([char]0x4F5C) + [string]([char]0x6210)
    $JapaneseCustomMessages = "japanese.AddToPathTask=$jpPathDesc`r`njapanese.DesktopIconTask=$jpDesktopDesc"
  }

  New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
  $ResolvedOutDir = (Resolve-Path -LiteralPath $OutDir).Path

  $IssText = [System.IO.File]::ReadAllText($TemplatePath)
  $IssText = $IssText.Replace("{{CLEAN_VERSION}}", $CleanVersion)
  $IssText = $IssText.Replace("{{TAG}}", $Tag)
  $IssText = $IssText.Replace("{{ARCH_LABEL}}", $ArchLabel)
  $IssText = $IssText.Replace("{{OUTPUT_DIR}}", $ResolvedOutDir)
  $IssText = $IssText.Replace("{{ICON_PATH}}", $IconPath)
  $IssText = $IssText.Replace("{{SOURCE_DIR}}", $PayloadDir)
  $IssText = $IssText.Replace("{{LANGUAGES_BLOCK}}", $LanguagesBlock)
  $IssText = $IssText.Replace("{{JAPANESE_CUSTOM_MESSAGES}}", $JapaneseCustomMessages)

  $IssPath = Join-Path $WorkDir "amatsubame.iss"
  # Write UTF-8 with BOM so Inno Setup 6 decodes Japanese custom messages cleanly.
  $Utf8WithBom = New-Object System.Text.UTF8Encoding($true)
  [System.IO.File]::WriteAllText($IssPath, $IssText, $Utf8WithBom)

  if ($StageOnly) {
    $StageOut = Join-Path $ResolvedOutDir "amatsubame-$Tag-windows-$ArchLabel-setup-stage"
    if (Test-Path -LiteralPath $StageOut) {
      Remove-Item -LiteralPath $StageOut -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $StageOut | Out-Null
    Copy-Item -LiteralPath $IssPath -Destination (Join-Path $StageOut "amatsubame.iss") -Force
    Copy-Item -Path $PayloadDir -Destination (Join-Path $StageOut "payload") -Recurse -Force
    Write-Host "Staged Windows installer directory: $StageOut"
    return
  }

  if ([string]::IsNullOrWhiteSpace($IsccPath)) {
    throw "ISCC.exe (Inno Setup 6) not found. Install Inno Setup 6 or pass -StageOnly."
  }

  & $IsccPath "/Q" $IssPath
  if ($LASTEXITCODE -ne 0) {
    throw "ISCC.exe failed with exit code $LASTEXITCODE"
  }

  $SetupName = "amatsubame-$Tag-windows-$ArchLabel-setup.exe"
  $SetupPath = Join-Path $ResolvedOutDir $SetupName
  if (-not (Test-Path -LiteralPath $SetupPath)) {
    throw "Expected installer output not found: $SetupPath"
  }

  $sha = [System.Security.Cryptography.SHA256]::Create()
  try {
    $stream = [System.IO.File]::OpenRead($SetupPath)
    try {
      $Hash = ([System.BitConverter]::ToString($sha.ComputeHash($stream)) -replace "-", "").ToLowerInvariant()
    } finally {
      $stream.Dispose()
    }
  } finally {
    $sha.Dispose()
  }
  $ShaLine = "$Hash  $SetupName"
  [System.IO.File]::WriteAllText(
    (Join-Path $ResolvedOutDir "$SetupName.sha256"),
    "$ShaLine`n",
    (New-Object System.Text.UTF8Encoding($false))
  )

  Write-Host "Built Windows installer: $SetupPath"
  Write-Host $ShaLine
}
finally {
  if (Test-Path -LiteralPath $WorkDir) {
    Remove-Item -LiteralPath $WorkDir -Recurse -Force -ErrorAction SilentlyContinue
  }
}
