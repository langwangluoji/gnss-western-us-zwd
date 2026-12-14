param([string]$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path)
$ErrorActionPreference = 'Stop'
$archive = Join-Path $Root 'experiments/archive-2026-11'
$active = Join-Path $Root 'experiments/us'
foreach ($dir in @((Join-Path $Root 'experiments'), $archive, $active)) {
    if ((Get-Item -LiteralPath $dir -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw $dir }
}
foreach ($entry in (Get-ChildItem -LiteralPath $archive -Force)) {
    if ($entry.Name -notmatch '^(202611[0-9]{2}_|local_baselines_(2019_20261118|full2019)$)') { continue }
    if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw $entry.FullName }
    $aliasPath = Join-Path $active $entry.Name
    if (Test-Path -LiteralPath $aliasPath) {
        $existing = Get-Item -LiteralPath $aliasPath -Force
        if ($entry.PSIsContainer) {
            if ($existing.LinkType -ne 'Junction' -or @($existing.Target)[0] -ne $entry.FullName) { throw $aliasPath }
        } elseif (![System.Linq.Enumerable]::SequenceEqual([IO.File]::ReadAllBytes($aliasPath), [IO.File]::ReadAllBytes($entry.FullName))) { throw $aliasPath }
        continue
    }
    if ($entry.PSIsContainer) {
        New-Item -ItemType Junction -Path $aliasPath -Target $entry.FullName | Out-Null
        attrib.exe +h /l $aliasPath
    } else {
        New-Item -ItemType HardLink -Path $aliasPath -Target $entry.FullName | Out-Null
    }
}
