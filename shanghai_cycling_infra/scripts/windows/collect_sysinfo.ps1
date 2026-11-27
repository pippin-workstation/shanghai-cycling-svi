# Collect what the pipeline setup needs to know about this workstation.
# Run in PowerShell:  powershell -ExecutionPolicy Bypass -File scripts\windows\collect_sysinfo.ps1
# Writes svipipe_sysinfo.txt to the Desktop; nothing is installed or changed.
$out = Join-Path $HOME "Desktop\svipipe_sysinfo.txt"
$env:WSL_UTF8 = "1"
& {
    "== OS =="
    Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, OSArchitecture
    "== CPU / RAM =="
    Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
    "RAM_GB: {0:N0}" -f ((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
    "== GPU =="
    nvidia-smi
    "== Disks =="
    Get-PSDrive -PSProvider FileSystem |
        Select-Object Name, @{n = 'UsedGB'; e = { [math]::Round($_.Used / 1GB) } }, @{n = 'FreeGB'; e = { [math]::Round($_.Free / 1GB) } }
    "== WSL / Docker =="
    wsl --status
    wsl -l -v
    docker --version
    "== Python / conda / git =="
    python --version
    conda --version
    git --version
    "== Network =="
    foreach ($u in "https://www.modelscope.cn", "https://huggingface.co", "https://hf-mirror.com",
                   "https://pypi.org/simple/pip/", "https://download.pytorch.org/whl/",
                   "https://registry-1.docker.io/v2/") {
        try {
            $r = Invoke-WebRequest $u -Method Head -TimeoutSec 8 -UseBasicParsing
            "$u -> $($r.StatusCode)"
        } catch {
            if ($_.Exception.Response) { "$u -> HTTP $([int]$_.Exception.Response.StatusCode) (reachable)" }
            else { "$u -> unreachable" }
        }
    }
} *>&1 | Out-String -Width 200 | Out-File -FilePath $out -Encoding utf8
Write-Host "Saved $out"
