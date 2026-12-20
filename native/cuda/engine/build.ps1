# Build the Bozkurt CUDA engine (compile only; nothing is launched on the GPU).
#
#   powershell -ExecutionPolicy Bypass -File native\cuda\engine\build.ps1
#
# Produces:
#   build\bozkurt_cuda_ext.pyd   PyTorch extension (Python module bozkurt_cuda_ext)
#   build\bozkurt_cuda.lib      static C ABI library for the Rust crate
#   build\bozkurt_cuda_*.o      nvcc objects
#
# The Python extension is also buildable later through bench.py (torch/ninja).
[CmdletBinding()]
param(
    [string]$CudaHome = "",
    [string]$Venv = "",
    [string]$PythonHome = "",
    [switch]$SkipRust,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$root = (Resolve-Path (Join-Path $here "..\..\..")).Path

if (-not $CudaHome) {
    if ($env:CUDA_HOME) { $CudaHome = $env:CUDA_HOME }
    elseif ($env:CUDA_PATH) { $CudaHome = $env:CUDA_PATH }
    else { $CudaHome = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2" }
}
if (-not $Venv) { $Venv = Join-Path $root ".venv" }

# Derive the base Python install from pyvenv.cfg when not given.
if (-not $PythonHome) {
    $cfg = Join-Path $Venv "pyvenv.cfg"
    if (Test-Path $cfg) {
        $line = Select-String -Path $cfg -Pattern '^home\s*=\s*(.+)$' | Select-Object -First 1
        if ($line) { $PythonHome = $line.Matches[0].Groups[1].Value.Trim() }
    }
}

$nvcc = Join-Path $CudaHome "bin\nvcc.exe"
$torchInc = Join-Path $Venv "Lib\site-packages\torch\include"
$torchLib = Join-Path $Venv "Lib\site-packages\torch\lib"
$pyInc = Join-Path $PythonHome "Include"
$pyLib = Join-Path $PythonHome "libs"

foreach ($p in @($nvcc, $torchInc, $torchLib, $pyInc, $pyLib)) {
    if (-not (Test-Path $p)) { throw "missing required path: $p" }
}

# Make sure MSVC is usable. The OpenCode shell usually has it; otherwise pull
# the environment out of vcvars64.bat.
function Import-VcVars {
    $candidates = @(
        "D:\tools\VisualStudio\VC\Auxiliary\Build\vcvars64.bat",
        (Join-Path $env:ProgramFiles "Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        (Join-Path $env:ProgramFiles "Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        (Join-Path $env:ProgramFiles "Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat")
    )
    foreach ($vcvars in $candidates) {
        if (Test-Path $vcvars) {
            Write-Host "importing MSVC environment from $vcvars"
            cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
                if ($_ -match '^([^=][^=]*)=(.*)$') {
                    Set-Item -Path ("env:" + $matches[1]) -Value $matches[2]
                }
            }
            return
        }
    }
    throw "cl.exe not on PATH and vcvars64.bat not found"
}

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue) -or -not $env:INCLUDE) {
    Import-VcVars
}

$build = Join-Path $here "build"
$obj = Join-Path $build "obj"
if ($Clean) { Remove-Item -Recurse -Force $build -ErrorAction SilentlyContinue }
New-Item -ItemType Directory -Force -Path $obj | Out-Null

# SM86 is the primary target (RTX 3060); the others are compile-only guards.
$gencodes = @(
    "-gencode=arch=compute_80,code=sm_80",
    "-gencode=arch=compute_86,code=sm_86",
    "-gencode=arch=compute_89,code=sm_89",
    "-gencode=arch=compute_90,code=sm_90",
    "-gencode=arch=compute_90,code=compute_90"
)

$nvccArgs = @(
    "-O3", "-std=c++17", "--expt-relaxed-constexpr",
    "-Xcompiler", "/Zc:preprocessor",
    "-Xcompiler", "/EHsc",
    "-Xcompiler", "/MD",
    "-Xcompiler", "/O2",
    "-I$here\include",
    "-I$CudaHome\include"
) + $gencodes

$cuSources = @("bozkurt_cuda_common.cu", "bozkurt_workspace.cu", "bozkurt_swiglu.cu", "bozkurt_wkv7.cu")
$cuObjects = @()

foreach ($src in $cuSources) {
    $out = Join-Path $obj ($src -replace '\.cu$', '.o')
    Write-Host "nvcc  $src"
    & $nvcc @nvccArgs -c (Join-Path $here "src\$src") -o $out
    if ($LASTEXITCODE -ne 0) { throw "nvcc failed for $src" }
    $cuObjects += $out
}

Write-Host "cl    bindings\bozkurt_cuda_ext.cpp"
$clArgs = @(
    "/nologo", "/c", "/std:c++17", "/O2", "/MD", "/EHsc",
    "/wd4819", "/wd4251", "/wd4244", "/wd4267", "/wd4275",
    "/wd4018", "/wd4190", "/wd4624", "/wd4067", "/wd4068",
    "/DTORCH_EXTENSION_NAME=bozkurt_cuda_ext",
    "/DTORCH_API_INCLUDE_EXTENSION_H",
    "/I$torchInc",
    "/I$torchInc\torch\csrc\api\include",
    "/I$CudaHome\include",
    "/I$here\include",
    "/I$pyInc",
    (Join-Path $here "bindings\bozkurt_cuda_ext.cpp"),
    "/Fo$obj\bozkurt_cuda_ext.obj"
)
& cl.exe @clArgs
if ($LASTEXITCODE -ne 0) { throw "cl failed for bozkurt_cuda_ext.cpp" }

Write-Host "lib   bozkurt_cuda.lib"
$staticLib = Join-Path $build "bozkurt_cuda.lib"
& lib.exe /nologo "/OUT:$staticLib" @cuObjects
if ($LASTEXITCODE -ne 0) { throw "lib failed" }

Write-Host "link  bozkurt_cuda_ext.pyd"
$pythonLibFile = (Get-ChildItem (Join-Path $pyLib "python*.lib") | Select-Object -First 1).Name
$pyd = Join-Path $build "bozkurt_cuda_ext.pyd"
$linkArgs = @(
    "/nologo", "/DLL",
    "$obj\bozkurt_cuda_ext.obj"
) + $cuObjects + @(
    "c10.lib", "c10_cuda.lib", "torch_cpu.lib", "torch_cuda.lib",
    "-INCLUDE:?warp_size@cuda@at@@YAHXZ", "torch.lib",
    "/LIBPATH:$torchLib", "torch_python.lib",
    "/LIBPATH:$pyLib", $pythonLibFile,
    "/LIBPATH:$CudaHome\lib\x64", "cudart.lib",
    "/OUT:$pyd"
)
& link.exe @linkArgs
if ($LASTEXITCODE -ne 0) { throw "link failed" }

if (-not $SkipRust) {
    if (Get-Command cargo.exe -ErrorAction SilentlyContinue) {
        Write-Host "cargo build (rust FFI crate)"
        $env:BOZKURT_CUDA_LIB_DIR = $build
        $env:CUDA_PATH = $CudaHome
        $env:CUDA_HOME = $CudaHome
        Push-Location (Join-Path $here "rust")
        try {
            & cargo build --release
            if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
            # Link (but never run) the test harness to prove the FFI resolves.
            & cargo test --release --no-run
            if ($LASTEXITCODE -ne 0) { throw "cargo test --no-run failed" }
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "cargo not found; skipping Rust crate"
    }
}

Write-Host ""
Write-Host "done:"
Write-Host "  $pyd"
Write-Host "  $staticLib"
