# PowerShell 5.1 でも実行できるよう、外部テストモジュールを使わない。
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\windows-dependencies.ps1"

& {
  . "$PSScriptRoot\windows-replace.ps1"
  foreach ($fail in @($false, $true)) {
    $dir = (New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid()))).FullName
    $stage = (New-Item -ItemType Directory -Path "$dir\stage").FullName
    $attempts = [Collections.Generic.List[string]]::new()
    try {
      foreach ($file in 'amatsubame.exe', 'amatsubame.commit') {
        Set-Content "$dir\$file" 'old'
        Set-Content "$stage\$file" 'new'
      }
      New-Item -ItemType Directory "$dir\amatsubame_AmatsubameVulkan.bundle" | Out-Null
      New-Item -ItemType Directory "$stage\amatsubame_AmatsubameVulkan.resources" | Out-Null
      try {
        Invoke-ServerReplacement $dir $stage {
          $attempts.Add((Get-Content "$dir\amatsubame.exe"))
          if ($fail -and $attempts.Count -eq 1) { throw '起動失敗' }
        }
      } catch {
        if (-not $fail -or $_.Exception.Message -notlike '*旧版を再起動*') { throw }
      }
      $expected = if ($fail) { 'new,old' } else { 'new' }
      if (($attempts -join ',') -ne $expected -or
          (Get-Content "$dir\amatsubame.commit") -ne $attempts[-1] -or
          (Test-Path "$dir\amatsubame_AmatsubameVulkan.bundle") -ne $fail -or
          (Test-Path "$dir\amatsubame_AmatsubameVulkan.resources") -eq $fail) {
        throw '実行ファイル・コミット・リソースの差し替え結果が一致しません'
      }
    } finally {
      Remove-Item -LiteralPath $dir -Recurse -Force
    }
  }
}

& {
  . "$PSScriptRoot\windows-update.ps1"
  Assert-GitConfigEnvironment @{}
  Assert-GitConfigEnvironment @{ GIT_CONFIG_COUNT = '0' }
  $config = @{ GIT_CONFIG_COUNT = '1'; GIT_CONFIG_KEY_0 = 'credential.helper'; GIT_CONFIG_VALUE_0 = '' }
  Assert-GitConfigEnvironment $config
  foreach ($name in 'GIT_CONFIG_VALUE_0', 'GIT_CONFIG_KEY_0', 'GIT_CONFIG_COUNT') {
    $invalid = $config.Clone()
    if ($name -eq 'GIT_CONFIG_COUNT') { $invalid[$name] = '-1' } else { $invalid.Remove($name) }
    try {
      Assert-GitConfigEnvironment $invalid
      throw '不完全な設定が受理されました'
    } catch {
      if ($_.Exception.Message -notlike "*$name*PowerShell*") { throw }
    }
  }

  # 実機の依存導入を防ぎ、初期化が Git 更新より後であることも検証する。
  $fixture = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid()))
  Copy-Item "$PSScriptRoot\install.ps1", "$PSScriptRoot\windows-update.ps1" -Destination $fixture
  Set-Content "$fixture\windows-dependencies.ps1" 'throw "build-init"'
  function git {
    $calls.Add($args -join ' ')
    $failed = $calls.Count -eq $stopAt
    Set-Variable -Scope 1 -Name LASTEXITCODE -Value ([int]$failed)
    if (-not $failed -and $args[0] -eq 'rev-parse') { 'feature/test' }
    if (-not $failed -and $args[0] -eq 'tag') { @('v0.1.0', 'v0.2.0', 'v0.3.0-rc.1') }
  }
  $nightlyCommands = @('status --porcelain', 'rev-parse --abbrev-ref HEAD', 'checkout main',
    'fetch origin main', 'pull --ff-only origin main')
  for ($stopAt = 1; $stopAt -le $nightlyCommands.Count + 1; $stopAt++) {
    $calls = [Collections.Generic.List[string]]::new()
    try {
      & "$fixture\install.ps1" -Update -Channel nightly
      throw 'Git の失敗が無視されました'
    } catch {
      if ($stopAt -gt $nightlyCommands.Count) {
        if ($_.Exception.Message -ne 'build-init') { throw }
      } elseif ($_.Exception.Message -notlike "git $($nightlyCommands[$stopAt - 1])*終了コード 1*") { throw }
    }
    if (($calls -join '|') -ne ($nightlyCommands[0..($stopAt - 1)] -join '|')) {
      throw 'Nightly の Git 実行順序が不正です'
    }
  }

  $stableCommands = @('status --porcelain', 'fetch --tags --force origin',
    'tag -l v[0-9]*.[0-9]*.[0-9]*', 'checkout --detach refs/tags/v0.2.0')
  for ($stopAt = 1; $stopAt -le $stableCommands.Count + 1; $stopAt++) {
    $calls = [Collections.Generic.List[string]]::new()
    try {
      & "$fixture\install.ps1" -Update
      throw 'Stable の Git 失敗が無視されました'
    } catch {
      if ($stopAt -gt $stableCommands.Count) {
        if ($_.Exception.Message -ne 'build-init') { throw }
      } else {
        $escaped = [Management.Automation.WildcardPattern]::Escape("git $($stableCommands[$stopAt - 1])")
        if ($_.Exception.Message -notlike "$escaped*終了コード 1*") { throw }
      }
    }
    if (($calls -join '|') -ne ($stableCommands[0..($stopAt - 1)] -join '|')) {
      throw 'Stable の Git 実行順序が不正です'
    }
  }

  $stopAt = 99
  $calls = [Collections.Generic.List[string]]::new()
  try {
    & "$fixture\install.ps1" -Update -Channel stable -TargetRef v0.1.0
    throw 'build-init に到達しませんでした'
  } catch {
    if ($_.Exception.Message -ne 'build-init') { throw }
  }
  $explicitStable = @('status --porcelain', 'fetch --tags --force origin', 'checkout --detach refs/tags/v0.1.0')
  if (($calls -join '|') -ne ($explicitStable -join '|')) {
    throw 'TargetRef 指定時の Stable Git 実行順序が不正です'
  }
  Remove-Item -LiteralPath "$fixture\install.ps1", "$fixture\windows-update.ps1", "$fixture\windows-dependencies.ps1"
  Remove-Item -LiteralPath $fixture.FullName
}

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
    if (((Get-ReleaseBuildOptions) -join '|') -ne '-c|release|-Xcc|-IC:\Vulkan SDK\Include|-Xlinker|/LIBPATH:C:\Vulkan SDK\Lib|-Xlinker|/DELAYLOAD:vulkan-1.dll|-Xlinker|delayimp.lib') {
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

  . "$PSScriptRoot\windows-replace.ps1"
  if ((Format-RelaunchArguments 'app') -ne 'app --no-open') { throw 'app 再起動引数に --no-open が付与されていません' }
  if ((Format-RelaunchArguments 'app --open --port 8080') -ne 'app --open --port 8080 --no-open') { throw '--open 後の --no-open 付与に失敗しました' }
  if ((Format-RelaunchArguments 'app --no-open --port 8080') -ne 'app --no-open --port 8080') { throw '既存の --no-open が重複付与されました' }
  if ((Format-RelaunchArguments 'app --no-open --open') -ne 'app --no-open --open --no-open') { throw '末尾 --open の上書きに失敗しました' }

  . "$PSScriptRoot\windows-update.ps1"
  $picked = Select-LatestStableReleaseTag @('v0.1.0', 'v0.10.0', 'v0.2.0', 'v1.0.0-rc.1', 'invalid')
  if ($picked -ne 'v0.10.0') { throw "安定版タグ選択が不正です: $picked" }
  if ($null -ne (Select-LatestStableReleaseTag @('v0.2.0-beta.1', 'nightly'))) { throw 'プレリリースを除外できていません' }
  Write-Host 'OK'
} finally {
  $env:VULKAN_SDK = $original
}
