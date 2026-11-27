# Create (or update) the svipipe conda environment, add PyTorch for the GPU
# stages, and run the tests.
# Usage, from shanghai_cycling_infra:
#   powershell -ExecutionPolicy Bypass -File scripts\windows\setup_env.ps1 -Cuda cu124
# -Cuda: cu118 | cu121 | cu124 | cu128 (RTX 50-series) | cpu | none (skip PyTorch)
# In mainland China, configure the conda and pip mirrors first (README, "Set up").
param(
    [string]$EnvName = "svipipe",
    [string]$Cuda = "cu124"
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")

$exists = conda env list | Select-String -Pattern "^\s*$EnvName\s"
if ($exists) {
    conda env update -n $EnvName -f environment.yml --prune
} else {
    conda env create -n $EnvName -f environment.yml
}
conda run -n $EnvName python -m pip install -e . --no-deps

if ($Cuda -ne "none") {
    $index = "https://download.pytorch.org/whl/$Cuda"
    conda run -n $EnvName python -m pip install torch torchvision --index-url $index
    conda run -n $EnvName python -m pip install -r requirements-gpu.txt
    conda run -n $EnvName python -c "import torch; print('torch', torch.__version__, 'CUDA available:', torch.cuda.is_available())"
}
conda run -n $EnvName python -m pytest -q
Write-Host ""
Write-Host "Done. Next:"
Write-Host "  conda activate $EnvName"
Write-Host "  python -m svipipe info -c configs\inner_ring.yaml"
Write-Host "  python -m svipipe smoke-test --full -c configs\inner_ring.yaml"
