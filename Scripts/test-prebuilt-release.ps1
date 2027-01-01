# package-release.ps1 と install.ps1 -Prebuilt / -Uninstall の往復検証（ネットワーク・Swift 不要）。
$ErrorActionPreference = "Stop"

$ScriptDir = $PSScriptRoot
$TmpRoot = Join-Path ([IO.Path]::GetTempPath()) ("amatsubame-prebuilt-test-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpRoot | Out-Null

try {
  $MockBin = Join-Path $TmpRoot "mock-bin"
  $MockRuntime = Join-Path $TmpRoot "mock-runtime"
  $DistRoot = Join-Path $TmpRoot "releases"
  $Tag = "v9.9.9"
  $TagDist = Join-Path $DistRoot $Tag
  $InstallDir = Join-Path $TmpRoot "install\bin"
  $FakeCommit = "0123456789abcdef0123456789abcdef01234567"

  New-Item -ItemType Directory -Force -Path (Join-Path $MockBin "amatsubame_AmatsubameVulkan.resources\Shaders") | Out-Null
  New-Item -ItemType Directory -Force -Path $MockRuntime | Out-Null
  New-Item -ItemType Directory -Force -Path $TagDist | Out-Null

  Set-Content -Path (Join-Path $MockBin "amatsubame.exe") -Value "mock-exe-bytes" -Encoding Ascii
  Set-Content -Path (Join-Path $MockBin "amatsubame_AmatsubameVulkan.resources\Shaders\stub.spv") -Value "spirv-stub" -Encoding Ascii
  Set-Content -Path (Join-Path $MockRuntime "swiftCore.dll") -Value "mock-swift-core" -Encoding Ascii
  Set-Content -Path (Join-Path $MockRuntime "Foundation.dll") -Value "mock-foundation" -Encoding Ascii

  # 1. アーカイブと SHA256SUMS.txt を生成
  & (Join-Path $ScriptDir "package-release.ps1") `
    -Tag $Tag `
    -BinDir $MockBin `
    -OutDir $TagDist `
    -Commit $FakeCommit `
    -RuntimeDllDir $MockRuntime `
    -Arch "x86_64"

  Copy-Item `
    -Path (Join-Path $TagDist "amatsubame-$Tag-windows-x86_64.zip.sha256") `
    -Destination (Join-Path $TagDist "SHA256SUMS.txt") -Force

  $FileUriBase = ([System.Uri]$DistRoot).AbsoluteUri.TrimEnd("/")

  # 2. Swift / VS Build Tools 不要の -Prebuilt インストール検証（ユーザーの PATH / スタートメニュー / .amatsubame は隔離）
  $MetaDir = Join-Path $TmpRoot "meta"
  $env:AMATSUBAME_HOME = $MetaDir
  try {
    & (Join-Path $ScriptDir "install.ps1") `
      -Prebuilt `
      -TargetRef $Tag `
      -InstallDir $InstallDir `
      -ReleaseBaseUrl $FileUriBase `
      -NoPathUpdate `
      -NoShortcut

    if (-not (Test-Path (Join-Path $InstallDir "amatsubame.exe"))) { throw "amatsubame.exe が配置されていません" }
    if ((Get-Content -Raw (Join-Path $InstallDir "amatsubame.commit")).Trim() -ne $FakeCommit) { throw "amatsubame.commit が一致しません" }
    if (-not (Test-Path (Join-Path $InstallDir "swiftCore.dll"))) { throw "swiftCore.dll が同梱配置されていません" }
    if (-not (Test-Path (Join-Path $InstallDir "Foundation.dll"))) { throw "Foundation.dll が同梱配置されていません" }
    if (-not (Test-Path (Join-Path $InstallDir "amatsubame_AmatsubameVulkan.resources\Shaders\stub.spv"))) { throw "シェーダーバンドルが配置されていません" }

    $meta = Get-Content -Raw (Join-Path $MetaDir "install.json") | ConvertFrom-Json
    if ($meta.install_mode -ne "prebuilt") { throw "install_mode が prebuilt ではありません" }
    if ($meta.release_tag -ne $Tag) { throw "release_tag が $Tag ではありません" }

    # 3. 改ざんされた SHA256SUMS.txt は検証失敗で拒否されること
    Set-Content -Path (Join-Path $TagDist "SHA256SUMS.txt") `
      -Value ("0000000000000000000000000000000000000000000000000000000000000000  amatsubame-$Tag-windows-x86_64.zip") `
      -Encoding Ascii

    $tamperedFailed = $false
    try {
      & (Join-Path $ScriptDir "install.ps1") `
        -Prebuilt `
        -TargetRef $Tag `
        -InstallDir (Join-Path $TmpRoot "tampered\bin") `
        -ReleaseBaseUrl $FileUriBase `
        -NoPathUpdate `
        -NoShortcut
    } catch {
      $tamperedFailed = $true
    }
    if (-not $tamperedFailed) {
      throw "SHA-256 改ざん検出に失敗しました"
    }

    # 4. -Uninstall でバイナリ・同梱 DLL・バンドル・メタデータが綺麗に削除されること
    & (Join-Path $ScriptDir "install.ps1") -Uninstall -NoShortcut

    foreach ($removed in @(
      (Join-Path $InstallDir "amatsubame.exe"),
      (Join-Path $InstallDir "amatsubame.commit"),
      (Join-Path $InstallDir "swiftCore.dll"),
      (Join-Path $InstallDir "Foundation.dll"),
      (Join-Path $InstallDir "amatsubame.runtime-dlls.txt"),
      (Join-Path $InstallDir "amatsubame_AmatsubameVulkan.resources"),
      (Join-Path $MetaDir "install.json")
    )) {
      if (Test-Path $removed) {
        throw "アンインストール後にファイルが残っています: $removed"
      }
    }
    # 5. Windows インストーラー（Inno Setup）のステージング検証（ISCC.exe 導入時は実コンパイルも検証）
    $InstallerOut = Join-Path $TmpRoot "installer-out"
    & (Join-Path $ScriptDir "build-windows-installer.ps1") `
      -Tag $Tag `
      -Archive (Join-Path $TagDist "amatsubame-$Tag-windows-x86_64.zip") `
      -OutDir $InstallerOut `
      -StageOnly

    $StageDir = Join-Path $InstallerOut "amatsubame-$Tag-windows-x86_64-setup-stage"
    $StagedIss = Join-Path $StageDir "amatsubame.iss"
    if (-not (Test-Path -LiteralPath $StagedIss)) { throw "amatsubame.iss がステージングされていません" }
    $IssBody = Get-Content -Raw -LiteralPath $StagedIss
    if ($IssBody -notmatch 'AppVersion=9\.9\.9') { throw "amatsubame.iss の AppVersion が不正です" }
    if ($IssBody -notmatch 'Parameters: "app"') { throw "スタートメニューショートカットに app 引数が設定されていません" }
    if ($IssBody -notmatch 'PrivilegesRequired=lowest') { throw "ユーザー領域インストール設定が不足しています" }
    if (-not (Test-Path -LiteralPath (Join-Path $StageDir "payload\amatsubame.exe"))) {
      throw "インストーラーペイロードに amatsubame.exe が含まれていません"
    }

    $IsccCandidate = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
    $IsccExists = ($null -ne $IsccCandidate) -or
      (Test-Path "C:\Program Files (x86)\Inno Setup 6\ISCC.exe") -or
      (Test-Path "C:\Program Files\Inno Setup 6\ISCC.exe")
    if ($IsccExists) {
      & (Join-Path $ScriptDir "build-windows-installer.ps1") `
        -Tag $Tag `
        -Archive (Join-Path $TagDist "amatsubame-$Tag-windows-x86_64.zip") `
        -OutDir $InstallerOut
      if (-not (Test-Path -LiteralPath (Join-Path $InstallerOut "amatsubame-$Tag-windows-x86_64-setup.exe"))) {
        throw "setup.exe が生成されていません"
      }
      if (-not (Test-Path -LiteralPath (Join-Path $InstallerOut "amatsubame-$Tag-windows-x86_64-setup.exe.sha256"))) {
        throw "setup.exe.sha256 が生成されていません"
      }
    }
  }
  finally {
    Remove-Item Env:\AMATSUBAME_HOME -ErrorAction SilentlyContinue
  }

  Write-Host "OK: Windows prebuilt release packaging, SHA-256 check, install, uninstall, and installer verified."
}
finally {
  if (Test-Path $TmpRoot) {
    Remove-Item -LiteralPath $TmpRoot -Recurse -Force -ErrorAction SilentlyContinue
  }
}
