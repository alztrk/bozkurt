# Build + run the fused residual+RMSNorm CUDA benchmark.
# Usage:  powershell -ExecutionPolicy Bypass -File native\cuda\fused_rmsnorm\run_bench.ps1
$ErrorActionPreference = "Stop"

$proj = "D:\projects\bozkurt"
$env:CUDA_HOME = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
$env:CUDA_PATH = $env:CUDA_HOME
$env:TORCH_CUDA_ARCH_LIST = "8.6"

$free = (Get-PSDrive D).Free
if ($free -lt 20GB) {
    throw "Less than 20GB free on D: (free=$([math]::Round($free/1GB,2))GB)"
}
Write-Host "Free space on D: $([math]::Round($free/1GB,2)) GB"

& "$proj\.venv\Scripts\python.exe" "$proj\native\cuda\fused_rmsnorm\bench.py"
exit $LASTEXITCODE
