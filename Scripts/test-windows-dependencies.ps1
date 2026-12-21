# PowerShell 5.1 でも実行できるよう、外部テストモジュールを使わない。
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\windows-dependencies.ps1"

function Test-WindowsBuildTools { return $script:toolsReady }
function Get-Command($Name, $CommandType, $ErrorAction) {
  if ($Name -eq 'swift.exe') { return $script:swiftReady }
  return $script:hasWinget
}
function Test-Path { return $script:sdkReady }
function Read-Host { return 'n' }
function winget.exe {
  $script:calls += $args[2]
  if ($args[2] -eq 'Microsoft.VisualStudio.2022.BuildTools' -and
      $args[-1] -notmatch 'Workload.VCTools --includeRecommended') { throw 'C++ 構成がありません' }
  $script:LASTEXITCODE = $script:result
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
  $result = 0
  function Update-BuildEnvironment {}
  Assert-Stopped '未検出' { Initialize-BuildDependencies -InstallDependencies }
  Write-Host 'OK'
} finally {
  $env:VULKAN_SDK = $original
}
