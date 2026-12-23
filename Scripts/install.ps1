# amatsubame ワンコマンドインストーラー＆アップデーター（Windows PowerShell）
# - リリースビルドして %LOCALAPPDATA%\amatsubame\bin へ amatsubame.exe とリソースを配置
# - ユーザー PATH への追加とスタートメニューショートカット（amatsubame Studio）を作成
# - %USERPROFILE%\.amatsubame\install.json に情報を記録し、`amatsubame update` / `-Update` で GitHub 最新版へ更新可能

[CmdletBinding()]
param(
  [string]$InstallDir = (Join-Path $env:LOCALAPPDATA "amatsubame\bin"),
  [string]$ModelsDir = "",
  [int]$Port = 8080,
  [switch]$Lan,
  [switch]$Update,
  [ValidateSet('stable', 'nightly')]
  [string]$Channel = 'stable',
  [string]$TargetRef = '',
  [switch]$StageOnly,
  [switch]$SkipBuild,
  [switch]$InstallDependencies,
  [switch]$Uninstall,
  [int]$WaitForPid = 0
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$MetaDir = Join-Path $env:USERPROFILE ".amatsubame"
$MetaFile = Join-Path $MetaDir "install.json"
$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
$ShortcutPath = Join-Path $StartMenuDir "amatsubame Studio.lnk"

if ($StageOnly -and (-not $Update -or -not $PSBoundParameters.ContainsKey('InstallDir'))) {
  throw '一時配置には -Update と -InstallDir が必要です。'
}
if (($Update -or $Uninstall) -and (Test-Path $MetaFile)) {
  try {
    $Prev = Get-Content -Raw -Path $MetaFile | ConvertFrom-Json
    if (-not $PSBoundParameters.ContainsKey("InstallDir") -and $Prev.prefix) { $InstallDir = $Prev.prefix }
    if ($Update) {
      if (-not $PSBoundParameters.ContainsKey("ModelsDir") -and $Prev.models_dir) { $ModelsDir = $Prev.models_dir }
      if (-not $PSBoundParameters.ContainsKey("Port") -and $Prev.port) { $Port = [int]$Prev.port }
      if (-not $PSBoundParameters.ContainsKey("Lan") -and $Prev.lan) { $Lan = $true }
      if (-not $PSBoundParameters.ContainsKey("Channel") -and $Prev.update_channel -in @('stable', 'nightly')) {
        $Channel = $Prev.update_channel
      }
    }
  } catch {}
}

if ($Uninstall) {
  if ($WaitForPid -gt 0) {
    Wait-Process -Id $WaitForPid -Timeout 10 -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 200
  }
  Write-Host "amatsubame をアンインストールしています..."
  $ExePath = Join-Path $InstallDir "amatsubame.exe"
  if (Test-Path $InstallDir) {
    Remove-Item -LiteralPath (Join-Path $InstallDir 'amatsubame.commit') -ErrorAction SilentlyContinue
    Remove-Item -Path $ExePath -Force -ErrorAction SilentlyContinue
    Remove-Item -Path (Join-Path $InstallDir "amatsubame.ico") -Force -ErrorAction SilentlyContinue
    Remove-Item -Path (Join-Path $InstallDir "amatsubame_AmatsubameVulkan.bundle") -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -Path (Join-Path $InstallDir "amatsubame_AmatsubameVulkan.resources") -Recurse -Force -ErrorAction SilentlyContinue
  }
  if (Test-Path $ShortcutPath) {
    Remove-Item -Path $ShortcutPath -Force -ErrorAction SilentlyContinue
  }
  if (Test-Path $MetaFile) {
    Remove-Item -Path $MetaFile -Force -ErrorAction SilentlyContinue
  }
  if (Test-Path $ExePath) {
    Write-Warning "amatsubame.exe が使用中のため削除できませんでした。起動中の amatsubame サーバーを停止してから再実行してください: $ExePath"
  }
  Write-Host "完了しました（%USERPROFILE%\.amatsubame の設定・会話履歴・モデルファイルは保持されています）。"
  exit 0
}

Push-Location $RepoRoot
try {
  if ($Update) {
    . "$PSScriptRoot\windows-update.ps1"
    Assert-GitConfigEnvironment ([Environment]::GetEnvironmentVariables())
    $Dirty = Invoke-UpdateGit status --porcelain
    if ($Dirty) {
      throw "リポジトリ ($RepoRoot) に未コミットの変更があるため自動更新を中止しました。git stash 等で退避してから再実行してください。"
    }
    if ($Channel -eq 'stable') {
      Write-Host "[0/3] GitHub (Stable リリースタグ) から最新の安定版を確認しています..."
      Invoke-UpdateGit fetch --tags --force origin | Out-Null
      if (-not [string]::IsNullOrWhiteSpace($TargetRef)) {
        if ($TargetRef -notmatch '^v\d+\.\d+\.\d+$') {
          throw "不正なリリースタグ指定です: $TargetRef"
        }
        $ResolvedTag = $TargetRef
      } else {
        $AllTags = @(Invoke-UpdateGit tag -l 'v[0-9]*.[0-9]*.[0-9]*')
        $ResolvedTag = Select-LatestStableReleaseTag $AllTags
      }
      if (-not $ResolvedTag) {
        throw '安定版リリースタグ（vX.Y.Z）が見つかりません。開発版を使う場合は -Channel nightly を指定してください。'
      }
      Invoke-UpdateGit checkout --detach "refs/tags/$ResolvedTag" | Out-Null
    } else {
      Write-Host "[0/3] GitHub (Nightly: origin/main) から最新の変更を確認しています..."
      $Branch = Invoke-UpdateGit rev-parse --abbrev-ref HEAD
      if ([string]::IsNullOrWhiteSpace($Branch)) { throw '現在のブランチ名を取得できませんでした。' }
      if ($Branch -ne "main") {
        Invoke-UpdateGit checkout main
      }
      Invoke-UpdateGit fetch origin main
      Invoke-UpdateGit pull --ff-only origin main
    }
  }

  $Revision = ''
  if (Test-Path (Join-Path $RepoRoot '.git')) {
    . "$PSScriptRoot\windows-update.ps1"
    $Revision = Invoke-UpdateGit rev-parse HEAD
  }
  # DevShell の初期化で空の Git 設定値が消えることがあるため、更新を先に済ませる。
  . "$PSScriptRoot\windows-dependencies.ps1"
  Initialize-BuildDependencies -SkipBuild:$SkipBuild -InstallDependencies:$InstallDependencies
  Initialize-WindowsBuildEnvironment
  $buildOptions = @(Get-ReleaseBuildOptions)
  if (-not $SkipBuild) {
    Write-Host "[1/3] amatsubame をリリースビルドしています (swift build -c release)..."
    swift build @buildOptions
    if ($LASTEXITCODE -ne 0) { throw "swift build failed." }
  }

  $BinPath = swift build @buildOptions --show-bin-path
  if ($LASTEXITCODE -ne 0 -or -not $BinPath) { throw 'ビルド先を取得できませんでした。' }
  $BinPath = $BinPath.Trim()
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

  if ($Revision -match '^[0-9a-f]{40}$') {
    Set-Content -LiteralPath (Join-Path $InstallDir 'amatsubame.commit') -Value $Revision -Encoding Ascii
  }
  if ($StageOnly) { return }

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

  $SrcIcon = Join-Path $RepoRoot "Assets\Icons\amatsubame.ico"
  $DstIcon = Join-Path $InstallDir "amatsubame.ico"
  if (Test-Path $SrcIcon) {
    Copy-Item -Path $SrcIcon -Destination $DstIcon -Force
  }

  $WshShell = New-Object -ComObject WScript.Shell
  $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
  $Shortcut.TargetPath = Join-Path $InstallDir "amatsubame.exe"
  $Shortcut.Arguments = $ArgsStr
  $Shortcut.WorkingDirectory = $env:USERPROFILE
  $Shortcut.Description = "amatsubame Studio — Local Qwen4 LLM Inference & OpenAI Server"
  if (Test-Path $DstIcon) {
    $Shortcut.IconLocation = "$DstIcon,0"
  }
  $Shortcut.Save()

  New-Item -ItemType Directory -Force -Path $MetaDir | Out-Null
  @{
    repo_root      = $RepoRoot
    prefix         = $InstallDir
    models_dir     = $ModelsDir
    port           = $Port
    lan            = [bool]$Lan
    update_channel = $Channel
  } | ConvertTo-Json | Set-Content -Path $MetaFile -Encoding UTF8

  Write-Host ""
  Write-Host "amatsubame のインストールが完了しました！"
  Write-Host "  実行ファイル: $(Join-Path $InstallDir 'amatsubame.exe')"
  Write-Host "  ショートカット: $ShortcutPath"
  Write-Host ""
  Write-Host "使い方:"
  Write-Host "  amatsubame app                     # Studio UI をブラウザで起動"
  Write-Host "  amatsubame serve --host 0.0.0.0    # 他 PC からも接続できる OpenAI 互換サーバー起動"
  Write-Host "  amatsubame harness-config opencode # OpenCode / dsh / Continue / Aider / Cline 設定を出力"
  Write-Host "  amatsubame update                  # GitHub 最新版へワンコマンド更新"
}
finally {
  Pop-Location
}
