function Format-RelaunchArguments([string]$LaunchArgs) {
  $trimmed = $LaunchArgs.Trim()
  if (-not $trimmed) { return $trimmed }
  # 自己更新後の再起動でブラウザタブが重複オープンしないよう、末尾に --no-open を付与する。
  if ($trimmed -match '(?:^|\s)--no-open$' -or
      ($trimmed -match '(?:^|\s)--no-open(?:\s|$)' -and $trimmed -notmatch '(?:^|\s)--open(?:\s|$)')) {
    return $trimmed
  }
  return "$trimmed --no-open"
}

function Invoke-ServerReplacement($Directory, $Stage, [scriptblock]$Launch) {
  $backup = Join-Path $Stage 'backup'
  $placed = @()
  $saved = @()
  try {
    New-Item -ItemType Directory -Path $backup | Out-Null
    foreach ($name in 'amatsubame.exe', 'amatsubame.commit', 'amatsubame_AmatsubameVulkan.bundle', 'amatsubame_AmatsubameVulkan.resources') {
      $dest = Join-Path $Directory $name
      $src = Join-Path $Stage $name
      if (Test-Path -LiteralPath $dest) {
        Move-Item -LiteralPath $dest -Destination $backup
        $saved += $name
      }
      if (Test-Path -LiteralPath $src) {
        Move-Item -LiteralPath $src -Destination $dest
        $placed += $name
      }
    }
    & $Launch
  } catch {
    $failure = $_.Exception.Message
    foreach ($name in $placed) {
      Move-Item -LiteralPath (Join-Path $Directory $name) -Destination $Stage
    }
    foreach ($name in $saved) {
      Move-Item -LiteralPath (Join-Path $backup $name) -Destination $Directory
    }
    & $Launch
    if (Test-Path -LiteralPath $backup) { Remove-Item -LiteralPath $backup }
    throw "更新に失敗したため旧版を再起動しました。$failure"
  }
  Remove-Item -LiteralPath $backup -Recurse -Force
}
