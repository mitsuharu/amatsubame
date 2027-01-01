function Get-MSVCInstallation {
  $vswhere = Join-Path "${env:ProgramFiles(x86)}" "Microsoft Visual Studio\Installer\vswhere.exe"
  if (Test-Path $vswhere) {
    & $vswhere -latest -products '*' -version '[17.0,)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  }
}

function Initialize-WindowsBuildEnvironment {
  $vs = Get-MSVCInstallation
  if ($vs) {
    Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64 -no_logo'
  }
}

function Get-ReleaseBuildOptions {
  '-c', 'release'
  if ($env:VULKAN_SDK) {
    # Swift Build では MSVC の INCLUDE と LIB だけでは SDK を解決できない。
    # vulkan-1.dll は遅延ロードにして、Vulkan 未導入環境でも CPU バックエンドで起動可能にする。
    '-Xcc', "-I$env:VULKAN_SDK\Include",
    '-Xlinker', "/LIBPATH:$env:VULKAN_SDK\Lib",
    '-Xlinker', '/DELAYLOAD:vulkan-1.dll',
    '-Xlinker', 'delayimp.lib'
  }
}

function Test-WindowsBuildTools {
  if (-not (Get-MSVCInstallation)) { return $false }

  # Windows SDK は Visual Studio と別に導入したものも使用できる。
  $kits = Get-ItemPropertyValue 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots' KitsRoot10 -ErrorAction SilentlyContinue
  if ($kits) {
    foreach ($dir in (Get-ChildItem "$kits\Include" -Directory -Filter '10.*' -ErrorAction SilentlyContinue)) {
      # Windows PowerShell 5.1 では DirectoryInfo の文字列化で名前だけが返る場合がある。
      if ((Test-Path "$($dir.FullName)\um\Windows.h") -and (Test-Path "$kits\Lib\$($dir.Name)\um\x64\kernel32.lib")) { return $true }
    }
  }
  return $false
}

function Get-MissingDependencies([switch]$SkipBuild) {
  if (-not $SkipBuild -and -not (Test-WindowsBuildTools)) { 'Microsoft.VisualStudio.2022.BuildTools' }
  if (-not (Get-Command swift.exe -CommandType Application -ErrorAction SilentlyContinue)) { 'Swift.Toolchain' }
  if (-not $SkipBuild -and (-not $env:VULKAN_SDK -or
      -not (Test-Path "$env:VULKAN_SDK\Include\vulkan\vulkan.h") -or
      -not (Test-Path "$env:VULKAN_SDK\Lib\vulkan-1.lib") -or
      -not (Test-Path "$env:VULKAN_SDK\Bin\glslc.exe"))) { 'KhronosGroup.VulkanSDK' }
}

function Update-BuildEnvironment {
  # 起動中のシェル固有の PATH も残す。
  $sdk = [Environment]::GetEnvironmentVariable('VULKAN_SDK', 'User')
  if (-not $sdk) { $sdk = [Environment]::GetEnvironmentVariable('VULKAN_SDK', 'Machine') }
  if ($sdk) { $env:VULKAN_SDK = $sdk }
  $env:Path = (@($env:Path, [Environment]::GetEnvironmentVariable('Path', 'Machine'),
    [Environment]::GetEnvironmentVariable('Path', 'User')) -join ';')
}

function Assert-WindowsUpdateReady {
  if ((Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\WindowsUpdate\Auto Update\RebootRequired') -or
      (Test-Path 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Component Based Servicing\RebootPending')) {
    throw 'Windows Update または Windows コンポーネントの更新が再起動待ちです。更新の完了後に Windows を再起動し、install.ps1 を再実行してください。'
  }
}

function Install-WingetDependency($id, [string[]]$options) {
  # PowerShell 7 で呼び出し側がネイティブコマンドの失敗を例外化していても終了コードを判定する。
  $PSNativeCommandUseErrorActionPreference = $false
  $maxRetries = 3
  for ($retry = 0; $retry -le $maxRetries; $retry++) {
    Assert-WindowsUpdateReady
    & winget.exe @options
    $code = $LASTEXITCODE
    if ($code -eq 0) { return }
    $detail = '{0} (終了コード {1} / 0x{1:X8})' -f $id, $code
    # MSI の 1618 は winget を経由すると 0x8A150102 に変換される。
    if ($code -in @(1618, 0x8A150102)) {
      if ($retry -eq $maxRetries) {
        throw "$detail 別のインストールが続いています。完了を待ち、解消しなければ Windows を再起動して install.ps1 を再実行してください。"
      }
      Write-Warning "$detail 別のインストールが進行中です。30 秒後に再試行します ($($retry + 1)/$maxRetries)。"
      Start-Sleep -Seconds 30
      continue
    }
    $reason = switch ($code) {
      { $_ -in @(3010, 0x8A150109, 0x8A15010A) } { 'Windows を再起動して install.ps1 を再実行してください。' }
      0x8A150105 { 'ディスクの空き容量を確保してください。' }
      0x8A150107 { 'インターネット接続を確認してください。' }
      0x8A15010C { 'インストールがキャンセルされました。' }
      0x8A15010D { '別のバージョンが導入済みです。README.md の Windows 手順で構成を確認してください。' }
      default { '導入に失敗しました。直前の winget の出力と README.md の Windows 手順を確認してください。' }
    }
    throw "$detail $reason"
  }
}

function Initialize-BuildDependencies([switch]$SkipBuild, [switch]$InstallDependencies) {
  $missing = @(Get-MissingDependencies -SkipBuild:$SkipBuild)
  if (-not $missing) { return }
  Write-Host "不足しているビルド環境: $($missing -join ', ')"
  Assert-WindowsUpdateReady
  if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
    throw 'winget がありません。アプリ インストーラーを導入するか、README.md の Windows 手順で手動導入してください。'
  }
  if (-not $InstallDependencies -and (Read-Host 'winget で導入しますか？ [y/N]') -notin @('y','yes')) {
    throw '導入を中止しました。手動導入は README.md を参照してください。'
  }
  foreach ($id in $missing) {
    $options = @('install', '--id', $id, '--exact', '--source', 'winget')
    if ($id -eq 'Microsoft.VisualStudio.2022.BuildTools') {
      $options += @('--custom', '--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended')
    }
    Install-WingetDependency $id $options
  }
  Update-BuildEnvironment
  $remaining = @(Get-MissingDependencies -SkipBuild:$SkipBuild)
  if ($remaining) {
    throw "未検出: $($remaining -join ', ')。ターミナルを開き直して再実行してください。改善しない場合は README.md を参照してください。"
  }
}
