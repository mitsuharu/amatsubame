function Test-WindowsBuildTools {
  $vswhere = Join-Path "${env:ProgramFiles(x86)}" "Microsoft Visual Studio\Installer\vswhere.exe"
  if (-not (Test-Path $vswhere)) { return $false }
  $vs = & $vswhere -products '*' -version '[17.0,)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if (-not $vs) { return $false }

  # Windows SDK は Visual Studio と別に導入したものも使用できる。
  $kits = Get-ItemPropertyValue 'HKLM:\SOFTWARE\Microsoft\Windows Kits\Installed Roots' KitsRoot10 -ErrorAction SilentlyContinue
  if ($kits) {
    foreach ($dir in (Get-ChildItem "$kits\Include" -Directory -Filter '10.*' -ErrorAction SilentlyContinue)) {
      if ((Test-Path "$dir\um\Windows.h") -and (Test-Path "$kits\Lib\$($dir.Name)\um\x64\kernel32.lib")) { return $true }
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

function Initialize-BuildDependencies([switch]$SkipBuild, [switch]$InstallDependencies) {
  $missing = @(Get-MissingDependencies -SkipBuild:$SkipBuild)
  if (-not $missing) { return }
  Write-Host "不足しているビルド環境: $($missing -join ', ')"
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
    & winget.exe @options
    if ($LASTEXITCODE -ne 0) {
      throw "$id の導入に失敗しました (終了コード $LASTEXITCODE)。導入済みの場合は README.md の手順で構成を確認してください。"
    }
  }
  Update-BuildEnvironment
  $remaining = @(Get-MissingDependencies -SkipBuild:$SkipBuild)
  if ($remaining) {
    throw "未検出: $($remaining -join ', ')。ターミナルを開き直して再実行してください。改善しない場合は README.md を参照してください。"
  }
}
