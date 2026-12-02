# Reference copy: run it from tongji_data\_workstation on the TOSHIBA drive (it finds index.csv, the zip and repo\ relative to that folder).
# Step 1: extract the Inner Ring (+3 km buffer) panoramas from the citywide
# Baidu zip on this drive to a local disk of the workstation.
# Needs only Windows PowerShell 5.1 (no Python). Resumable: rerun the same
# command after an interruption; finished files are skipped.
#
# Usage (from this folder):
#   powershell -ExecutionPolicy Bypass -File 01_extract_panos.ps1 -Limit 200     # quick test
#   powershell -ExecutionPolicy Bypass -File 01_extract_panos.ps1 -Zone inner_ring
#   powershell -ExecutionPolicy Bypass -File 01_extract_panos.ps1 -Zone buffer_3km
param(
    [string]$Out = "D:\baidu_svi\baidu_pano_innerring_3km",
    [ValidateSet("inner_ring", "buffer_3km", "all")]
    [string]$Zone = "all",
    [int]$Limit = 0          # extract at most this many files (test run); 0 = all
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression.FileSystem

$driveRoot = Split-Path -Qualifier $PSScriptRoot          # e.g. E:
$index = Join-Path $PSScriptRoot "..\00_svi_raw\baidu_pano_innerring_3km\index.csv"
if (-not (Test-Path $index)) { throw "index.csv not found: $index" }

# The citywide zip sits in a top-level folder of the drive (Chinese name), so find it by file name.
$zipItem = Get-ChildItem -Path "$driveRoot\" -Directory -ErrorAction SilentlyContinue |
    ForEach-Object { Get-ChildItem -Path $_.FullName -Filter "shanghai.zip" -File -ErrorAction SilentlyContinue } |
    Select-Object -First 1
if (-not $zipItem) { throw "shanghai.zip not found one folder below $driveRoot\" }
$zipPath = $zipItem.FullName

New-Item -ItemType Directory -Force -Path $Out | Out-Null
$log = Join-Path $Out "extract_log.txt"
function Log($msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding UTF8
}

# Free space check (need the selected size plus 5 GB).
$rows = Import-Csv -Path $index -Encoding UTF8
if ($Zone -ne "all") { $rows = $rows | Where-Object { $_.zone -eq $Zone } }
$needGB = (($rows | Measure-Object -Property bytes -Sum).Sum / 1GB) + 5
$drive = Get-PSDrive -Name ((Split-Path -Qualifier $Out).TrimEnd(":"))
$freeGB = $drive.Free / 1GB
Log ("zip: {0}" -f $zipPath)
Log ("selected {0} files ({1}), need {2:N0} GB, free on {3}: {4:N0} GB" -f $rows.Count, $Zone, $needGB, $drive.Name, $freeGB)
if ($freeGB -lt $needGB) { throw "not enough free space on $($drive.Name):" }

# member name -> row
$want = @{}
foreach ($r in $rows) { $want[$r.member] = $r }

$zip = [IO.Compression.ZipFile]::OpenRead($zipPath)
try {
    $t0 = Get-Date; $seen = 0; $written = 0; $skipped = 0; $bytes = 0L
    foreach ($e in $zip.Entries) {                 # archive order = sequential reads
        $r = $want[$e.FullName]
        if (-not $r) { continue }
        $seen++
        $dst = Join-Path $Out ($r.relpath -replace "/", "\")
        if ((Test-Path $dst) -and ((Get-Item $dst).Length -eq [int64]$r.bytes)) {
            $skipped++
        } else {
            $dir = Split-Path -Parent $dst
            if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
            $tmp = "$dst.part"
            [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $tmp, $true)
            Move-Item -Force -Path $tmp -Destination $dst
            $written++; $bytes += [int64]$r.bytes
        }
        if ($seen % 2000 -eq 0) {
            $sec = ((Get-Date) - $t0).TotalSeconds
            $eta = ($rows.Count - $seen) * $sec / $seen / 60
            Log ("{0}/{1}  written {2}  skipped {3}  {4:N0} MB/s  ETA {5:N0} min" -f $seen, $rows.Count, $written, $skipped, ($bytes / 1MB / [math]::Max($sec, 1)), $eta)
        }
        if ($Limit -gt 0 -and $seen -ge $Limit) { break }
    }
    Log ("done: {0} matched, {1} written, {2} already present" -f $seen, $written, $skipped)
} finally {
    $zip.Dispose()
}
