param(
  [Parameter(Mandatory)][int]$ServerId,
  [Parameter(Mandatory)][string]$ServerDirectory,
  [ValidateSet('stable', 'nightly')][string]$Channel = 'stable',
  [string]$TargetRef = ''
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\windows-replace.ps1"

# 呼び出し元のサーバーだけを対象にする。同名プロセスや別のインストールは停止しない。
$parent = (Get-CimInstance Win32_Process -Filter "ProcessId=$PID").ParentProcessId
if ($ServerId -le 0 -or $parent -ne $ServerId) { throw '更新元プロセスを確認できません。' }
$server = Get-Process -Id $ServerId
$meta = Get-Content -Raw -Encoding UTF8 -LiteralPath "$env:USERPROFILE\.amatsubame\install.json" | ConvertFrom-Json
$dir = $meta.prefix
$exe = Join-Path $dir 'amatsubame.exe'
if ($server.Path -ne $exe) { throw 'インストール先の amatsubame.exe から更新してください。' }
$line = (Get-CimInstance Win32_Process -Filter "ProcessId=$ServerId").CommandLine
if ($line -notmatch '^\s*(?:"[^"]+"|\S+)\s+((?:app|serve)(?:\s.*)?)$') {
  throw 'サーバーの起動引数を取得できません。'
}
$launchArgs = Format-RelaunchArguments $Matches[1]
$listener = Get-NetTCPConnection -OwningProcess $ServerId -State Listen | Select-Object -First 1
if (-not $listener) { throw 'サーバーの待受ポートが不明です。' }
$port = $listener.LocalPort
$stage = (New-Item -ItemType Directory -Path (Join-Path $dir ([guid]::NewGuid()))).FullName
try {
  # DevShell の環境変更を再起動先に引き継がない。
  $installArgs = @('-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', "$PSScriptRoot\install.ps1", '-Update', '-StageOnly', '-InstallDir', $stage, '-Channel', $Channel)
  if ($Channel -eq 'stable' -and -not [string]::IsNullOrWhiteSpace($TargetRef)) {
    $installArgs += @('-TargetRef', $TargetRef)
  }
  & "$PSHOME\powershell.exe" @installArgs
  if ($LASTEXITCODE -ne 0) { throw 'ビルドに失敗したためサーバーを継続します。' }
  if (-not (Test-Path -LiteralPath "$stage\amatsubame.exe") -or
      (Get-Content -LiteralPath "$stage\amatsubame.commit" -Raw).Trim() -notmatch '^[a-f0-9]{40}$') {
    throw 'ビルド成果物が不完全です。'
  }
  if ($server.HasExited) { throw '更新元のサーバーが終了しました。' }
  $log = "$env:USERPROFILE\.amatsubame\update.log"
  Set-Content -LiteralPath $log -Encoding UTF8 -Value 'ビルド完了。サーバーを再起動します。'
  $server.Kill()
  if (-not $server.WaitForExit(15000)) { throw 'サーバーが停止しませんでした。' }
  Invoke-ServerReplacement $dir $stage {
    $child = Start-Process -FilePath $exe -ArgumentList $launchArgs -WorkingDirectory $ServerDirectory -WindowStyle Hidden -PassThru
    try {
      for ($i = 0; $i -lt 60; $i++) {
        if ($child.HasExited) { throw 'サーバーが起動直後に終了しました。' }
        if (Get-NetTCPConnection -State Listen -OwningProcess $child.Id -LocalPort $port -ErrorAction SilentlyContinue) {
          return
        }
        Start-Sleep -Milliseconds 500
      }
      throw 'サーバーが待受を開始しませんでした。'
    } catch {
      if (-not $child.HasExited) { $child.Kill(); $child.WaitForExit() }
      throw
    }
  }
  Add-Content -LiteralPath $log -Encoding UTF8 -Value '更新完了'
} catch {
  if ($log) { Add-Content -LiteralPath $log -Encoding UTF8 -Value $_.Exception.Message }
  throw
} finally {
  # 復旧自体が失敗した場合は手動復元できるよう旧ファイルを保持する。
  if (-not (Test-Path -LiteralPath "$stage\backup")) {
    Remove-Item -LiteralPath $stage -Recurse -Force
  }
}
