# Reference copy: run it from tongji_data\_workstation on the TOSHIBA drive (it finds index.csv, the zip and repo\ relative to that folder).
# Step 3: copy the pipeline code from this drive to the workstation and build
# the Python environment (conda env "svipipe", PyTorch with CUDA, tests).
# Needs Miniconda/Miniforge on PATH (`conda --version` works) and an NVIDIA driver.
#
# Usage: powershell -ExecutionPolicy Bypass -File 03_install_code.ps1 [-Dest D:\tongji] [-Cuda cu124]
param(
    [string]$Dest = "D:\tongji",
    [string]$Cuda = "cu124"
)
$ErrorActionPreference = "Stop"
if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "conda not found. Install Miniforge (https://conda-forge.org/download/) and open a new PowerShell."
}
$src = Join-Path $PSScriptRoot "repo\Tongji"
$dst = Join-Path $Dest "Tongji"
# /E copy subfolders; /XO keep newer files already at the destination; /NFL /NDL quiet
robocopy $src $dst /E /XO /NFL /NDL /NJH /NP | Out-Host
if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }

$pipe = Join-Path $dst "shanghai_cycling_infra"
Set-Location $pipe
powershell -ExecutionPolicy Bypass -File scripts\windows\setup_env.ps1 -Cuda $Cuda
if ($LASTEXITCODE -ne 0) { throw "setup_env.ps1 failed ($LASTEXITCODE)" }
Write-Host ""
Write-Host "Pipeline installed in $pipe"
