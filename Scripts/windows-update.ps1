function Invoke-UpdateGit {
  $output = git @args
  $code = $LASTEXITCODE
  if ($code -ne 0) {
    throw "git $($args -join ' ') に失敗しました（終了コード $code）。更新を中止します。"
  }
  return $output
}

function Assert-GitConfigEnvironment($Variables) {
  if (-not $Variables.Contains('GIT_CONFIG_COUNT')) { return }
  $count = 0
  $missing = 'GIT_CONFIG_COUNT'
  if ([int]::TryParse($Variables['GIT_CONFIG_COUNT'], [ref]$count) -and $count -ge 0) {
    for ($i = 0; $i -lt $count; $i++) {
      if ([string]::IsNullOrEmpty($Variables["GIT_CONFIG_KEY_$i"])) {
        $missing = "GIT_CONFIG_KEY_$i"
        break
      }
      # 空文字は有効な設定値なので、変数の有無で判定する。
      if (-not $Variables.Contains("GIT_CONFIG_VALUE_$i")) {
        $missing = "GIT_CONFIG_VALUE_$i"
        break
      }
    }
    if ($i -eq $count) { return }
  }
  throw "Git の環境変数 $missing が未設定または不正です。新しい PowerShell から .\Scripts\install.ps1 -Update を実行してください。"
}

function Select-LatestStableReleaseTag([string[]]$Tags) {
  $bestTag = $null
  $bestVersion = $null
  foreach ($raw in $Tags) {
    if (-not $raw) { continue }
    $tag = $raw.Trim()
    # プレリリースを除いた安定版 SemVer（vX.Y.Z）のみを対象とする。
    if ($tag -notmatch '^v(\d+\.\d+\.\d+)$') { continue }
    $ver = [version]$Matches[1]
    if (-not $bestVersion -or $ver -gt $bestVersion) {
      $bestVersion = $ver
      $bestTag = $tag
    }
  }
  return $bestTag
}
