# amatsubame ワンコマンドインストーラー（Windows PowerShell）
# - リリースビルドして %LOCALAPPDATA%\amatsubame\bin へ amatsubame.exe とリソースを配置
# - ユーザー PATH への追加とスタートメニューショートカット（amatsubame Studio）を作成

[CmdletBinding()]
param(
  [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "amatsubame\bin"),
  [string]$ModelsDir = "",
  [int]$Port = 8080,
  [switch]$Lan,
  [switch]$SkipBuild,
  [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
$ShortcutPath = Join-Path $StartMenuDir "amatsubame Studio.lnk"

if ($Uninstall) {
  Write-Host "amatsubame をアンインストールしています..."
  if (Test-Path $InstallDir) {
    Remove-Item -Path (Join-Path $InstallDir "amatsubame.exe") -Force -ErrorAction SilentlyContinue
    Remove-Item -Path (Join-Path $InstallDir "amatsubame_AmatsubameVulkan.bundle") -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -Path (Join-Path $InstallDir "amatsubame_AmatsubameVulkan.resources") -Recurse -Force -ErrorAction SilentlyContinue
  }
  if (Test-Path $ShortcutPath) {
    Remove-Item -Path $ShortcutPath -Force -ErrorAction SilentlyContinue
  }
  Write-Host "完了しました（%USERPROFILE%\.amatsubame の設定・モデルファイルは保持されています）。"
  exit 0
}

if (-not (Get-Command swift -ErrorAction SilentlyContinue)) {
  Write-Error "swift コマンドが見つかりません。winget install Swift.Toolchain 等で Swift 6.4 を導入してください。"
  exit 1
}

Push-Location $RepoRoot
try {
  if (-not $SkipBuild) {
    Write-Host "[1/3] amatsubame をリリースビルドしています (swift build -c release)..."
    swift build -c release
    if ($LASTEXITCODE -ne 0) { throw "swift build failed." }
  }

  $BinPath = (swift build -c release --show-bin-path).Trim()
  $BuiltExe = Join-Path $BinPath "amatsubame.exe"
  if (-not (Test-Path $BuiltExe)) {
    throw "リリースバイナリが見つかりません: $BuiltExe"
  }

  Write-Host "[2/3] $InstallDir へ配置しています..."
  New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
  Copy-Item -Path $BuiltExe -Destination (Join-Path $InstallDir "amatsubame.exe") -Force

  foreach ($BundleName in @("amatsubame_AmatsubameVulkan.bundle", "amatsubame_AmatsubameVulkan.resources")) {
    $SrcBundle = Join-Path $BinPath $BundleName
    if (Test-Path $SrcBundle) {
      $DstBundle = Join-Path $InstallDir $BundleName
      if (Test-Path $DstBundle) { Remove-Item -Path $DstBundle -Recurse -Force }
      Copy-Item -Path $SrcBundle -Destination $DstBundle -Recurse -Force
    }
  }

  # ユーザー環境変数 PATH へ追加（未登録の場合のみ）
  $CurrentUserPath = [Environment]::GetEnvironmentVariable("Path", "User")
  if (-not $CurrentUserPath) { $CurrentUserPath = "" }
  $Entries = $CurrentUserPath -split ";" | Where-Object { $_ -ne "" }
  if ($Entries -notcontains $InstallDir) {
    $NewPath = ($Entries + $InstallDir) -join ";"
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "ユーザー PATH に $InstallDir を追加しました（新しいターミナルから有効）。"
  }

  Write-Host "[3/3] スタートメニューへ amatsubame Studio ショートカットを作成しています..."
  $HostArg = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
  $ArgsStr = "app --host $HostArg --port $Port"
  if ($ModelsDir -ne "") {
    $ArgsStr = "$ArgsStr --models-dir `"$ModelsDir`""
  }

  $WshShell = New-Object -ComObject WScript.Shell
  $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
  $Shortcut.TargetPath = Join-Path $InstallDir "amatsubame.exe"
  $Shortcut.Arguments = $ArgsStr
  $Shortcut.WorkingDirectory = $env:USERPROFILE
  $Shortcut.Description = "amatsubame Studio — Local Qwen4 LLM Inference & OpenAI Server"
  $Shortcut.Save()

  Write-Host ""
  Write-Host "amatsubame のインストールが完了しました！"
  Write-Host "  実行ファイル: $(Join-Path $InstallDir 'amatsubame.exe')"
  Write-Host "  ショートカット: $ShortcutPath"
  Write-Host ""
  Write-Host "使い方:"
  Write-Host "  amatsubame app                  # Studio UI をブラウザで起動"
  Write-Host "  amatsubame serve --host 0.0.0.0 # 他 PC からも接続できる OpenAI 互換サーバー起動"
  Write-Host "  amatsubame dsh-config           # DeepSeek ハーネス (dsh) 用 YAML 設定を出力"
}
finally {
  Pop-Location
}
