# Reference copy: run it from tongji_data\_workstation on the TOSHIBA drive (it finds index.csv, the zip and repo\ relative to that folder).
# Step 2: check the extracted panoramas against index.csv.
# Writes verify_report.txt (and missing.csv if anything is missing) into -Out.
# Exit code 0 = complete and the sampled images open at 4096x2048; 1 = problems.
#
# Usage: powershell -ExecutionPolicy Bypass -File 02_verify_panos.ps1 [-Zone inner_ring]
param(
    [string]$Out = "D:\baidu_svi\baidu_pano_innerring_3km",
    [ValidateSet("inner_ring", "buffer_3km", "all")]
    [string]$Zone = "all",
    [int]$Sample = 50
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing

$index = Join-Path $PSScriptRoot "..\00_svi_raw\baidu_pano_innerring_3km\index.csv"
$rows = Import-Csv -Path $index -Encoding UTF8
if ($Zone -ne "all") { $rows = $rows | Where-Object { $_.zone -eq $Zone } }

$report = New-Object System.Collections.Generic.List[string]
$missing = New-Object System.Collections.Generic.List[object]
$wrongSize = 0
foreach ($r in $rows) {
    $p = Join-Path $Out ($r.relpath -replace "/", "\")
    if (-not (Test-Path $p)) { $missing.Add($r); continue }
    if ((Get-Item $p).Length -ne [int64]$r.bytes) { $wrongSize++; $missing.Add($r) }
}
foreach ($z in ($rows | Group-Object zone)) {
    $report.Add(("{0}: expected {1}" -f $z.Name, $z.Count))
}
$report.Add(("missing: {0}, wrong size: {1}" -f ($missing.Count - $wrongSize), $wrongSize))
$leftover = @(Get-ChildItem -Path $Out -Recurse -Filter "*.part" -File -ErrorAction SilentlyContinue).Count
$report.Add(("leftover .part files: {0}" -f $leftover))

# Open a random sample and check the size.
$bad = 0
$present = $rows | Where-Object { Test-Path (Join-Path $Out ($_.relpath -replace "/", "\")) }
foreach ($r in ($present | Get-Random -Count ([math]::Min($Sample, @($present).Count)))) {
    $p = Join-Path $Out ($r.relpath -replace "/", "\")
    try {
        $img = [System.Drawing.Image]::FromFile($p)
        if ($img.Width -ne 4096 -or $img.Height -ne 2048) { $bad++; $report.Add(("unexpected size {0}x{1}: {2}" -f $img.Width, $img.Height, $r.relpath)) }
        $img.Dispose()
    } catch { $bad++; $report.Add("cannot open: $($r.relpath)") }
}
$report.Add(("sample opened: {0}, problems: {1}" -f [math]::Min($Sample, @($present).Count), $bad))

$ok = ($missing.Count -eq 0) -and ($bad -eq 0) -and ($leftover -eq 0)
$report.Add($(if ($ok) { "RESULT: OK" } else { "RESULT: PROBLEMS" }))
$report | Set-Content -Path (Join-Path $Out "verify_report.txt") -Encoding UTF8
if ($missing.Count -gt 0) { $missing | Export-Csv -Path (Join-Path $Out "missing.csv") -NoTypeInformation -Encoding UTF8 }
$report | ForEach-Object { Write-Host $_ }
if ($ok) { exit 0 } else { exit 1 }
