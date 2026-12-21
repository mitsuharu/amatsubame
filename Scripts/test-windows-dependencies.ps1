# PowerShell 5.1 でも実行できるよう、外部テストモジュールを使わない。
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\windows-dependencies.ps1"

& {
  function Join-Path { 'vswhere.exe' }
  function vswhere.exe { 'C:\BuildTools' }
  function Get-ItemPropertyValue { 'C:\Kits' }
  function Get-ChildItem {
    [pscustomobject]@{ Name = '10.0.26100.0'; FullName = 'C:\Kits\Include\10.0.26100.0' }
  }
  function Test-Path($Path) {
    $Path -in @('vswhere.exe', 'C:\Kits\Include\10.0.26100.0\um\Windows.h',
      'C:\Kits\Lib\10.0.26100.0\um\x64\kernel32.lib')
  }
  if (-not (Test-WindowsBuildTools)) { throw 'Windows SDK の絶対パスを検出できません' }
  function Import-Module {
    if ($args[0] -ne 'C:\BuildTools\Common7\Tools\Microsoft.VisualStudio.DevShell.dll') { throw 'DevShell のパスが不正です' }
  }
  function Enter-VsDevShell($VsInstallPath, [switch]$SkipAutomaticLocation, $DevCmdArguments) {
    if ($VsInstallPath -ne 'C:\BuildTools' -or -not $SkipAutomaticLocation -or $DevCmdArguments -notmatch '-arch=x64') {
      throw '開発環境の初期化オプションが不正です'
    }
    $script:initialized = $true
  }
  $oldSdk = $env:VULKAN_SDK
  try {
    $env:VULKAN_SDK = 'C:\Vulkan SDK'
    Initialize-WindowsBuildEnvironment
    if (-not $script:initialized) { throw '開発環境が未設定です' }
    if (((Get-ReleaseBuildOptions) -join '|') -ne '-c|release|-Xcc|-IC:\Vulkan SDK\Include|-Xlinker|/LIBPATH:C:\Vulkan SDK\Lib') {
      throw 'Vulkan SDK の検索パスが不正です'
    }
  } finally {
    $env:VULKAN_SDK = $oldSdk
  }
}

function Test-WindowsBuildTools { return $script:toolsReady }
function Get-Command($Name, $CommandType, $ErrorAction) {
  if ($Name -eq 'swift.exe') { return $script:swiftReady }
  return $script:hasWinget
}
function Test-Path($Path) {
  if ($Path -like 'HKLM:*') { return $Path -like "*\$script:pending" }
  return $script:sdkReady
}
function Start-Sleep($Seconds) { $script:delays += $Seconds }
function Read-Host { return 'n' }
function winget.exe {
  $script:calls += $args[2]
  if ($args[2] -eq 'Microsoft.VisualStudio.2022.BuildTools' -and
      $args[-1] -notmatch 'Workload.VCTools --includeRecommended') { throw 'C++ 構成がありません' }
  $script:LASTEXITCODE = $script:result
  if ($script:busyCount -gt 0) {
    $script:busyCount--
    $script:LASTEXITCODE = -1978334974
  }
}
function Update-BuildEnvironment {
  $script:toolsReady = $script:swiftReady = $script:sdkReady = $true
}
function Assert-Stopped($pattern, [scriptblock]$action) {
  try { & $action } catch {
    if ($_.Exception.Message -match $pattern) { return }
    throw
  }
  throw "停止しませんでした: $pattern"
}

$original = $env:VULKAN_SDK
try {
  $env:VULKAN_SDK = 'C:\FakeSDK'
  $calls = @()
  $result = 0
  $delays = @()
  foreach ($pending in 'RebootRequired','RebootPending') {
    Assert-Stopped '再起動待ち' { Initialize-BuildDependencies -InstallDependencies }
  }
  $pending = ''
  if ((Get-MissingDependencies -SkipBuild) -ne 'Swift.Toolchain') { throw 'SkipBuild の依存判定' }
  Assert-Stopped 'winget がありません' { Initialize-BuildDependencies }
  $hasWinget = $true
  Assert-Stopped '中止' { Initialize-BuildDependencies }
  if ($calls.Count) { throw '確認前に導入しました' }
  Initialize-BuildDependencies -InstallDependencies
  if (($calls -join ',') -ne 'Microsoft.VisualStudio.2022.BuildTools,Swift.Toolchain,KhronosGroup.VulkanSDK') {
    throw '導入順序が不正です'
  }
  Initialize-BuildDependencies
  $sdkReady = $false
  Initialize-BuildDependencies -InstallDependencies
  if ($calls.Count -ne 4 -or $calls[-1] -ne 'KhronosGroup.VulkanSDK') { throw '重複導入' }
  $swiftReady = $sdkReady = $false
  $result = 42
  Assert-Stopped 'Swift.Toolchain.*42' { Initialize-BuildDependencies -InstallDependencies }
  if ($calls.Count -ne 5) { throw '失敗後も導入を継続しました' }
  if ($delays.Count) { throw '競合以外で再試行しました' }
  $calls = @()
  $result = 1618
  Assert-Stopped '1618.*再起動' { Initialize-BuildDependencies -InstallDependencies }
  if ($calls.Count -ne 4 -or ($delays -join ',') -ne '30,30,30') { throw '再試行の上限が不正です' }
  $calls = $delays = @()
  $result = -1978334971
  Assert-Stopped '0x8A150105.*空き容量' { Initialize-BuildDependencies -InstallDependencies }
  $result = 3010
  Assert-Stopped '3010.*再起動' { Initialize-BuildDependencies -InstallDependencies }
  if ($delays.Count) { throw '再試行できないエラーです' }
  $calls = @()
  $busyCount = 3
  $result = 0
  Initialize-BuildDependencies -InstallDependencies
  if (($calls -join ',') -ne 'Swift.Toolchain,Swift.Toolchain,Swift.Toolchain,Swift.Toolchain,KhronosGroup.VulkanSDK') {
    throw '競合解消後の導入順序が不正です'
  }
  $pending = 'RebootRequired'
  Initialize-BuildDependencies
  $pending = ''
  $swiftReady = $false
  function Update-BuildEnvironment {}
  Assert-Stopped '未検出' { Initialize-BuildDependencies -InstallDependencies }
  Write-Host 'OK'
} finally {
  $env:VULKAN_SDK = $original
}
