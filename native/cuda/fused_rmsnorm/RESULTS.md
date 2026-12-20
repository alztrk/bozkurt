# Fused residual + RMSNorm CUDA extension

Files:
- `fused_rmsnorm.cu` – pure-CUDA kernels (forward, backward/dx, dweight)
- `fused_rmsnorm.cpp` – PyTorch bindings (tensor handling, pybind)
- `fused_rmsnorm.h` – plain-CUDA launch API shared by the two above
- `bench.py` – JIT build, correctness check, benchmark
- `run_bench.ps1` – environment wrapper (CUDA_HOME, arch, free-space check)
- `bench_log.txt` – raw output of the final run

Build (measured): **successful** with
`torch 2.11.0+cu128`, nvcc from CUDA 13.2, MSVC 14.51, RTX 3060 (SM86),
`-gencode=arch=compute_86,code=sm_86`.

Two real build issues had to be fixed:
1. CUDA 13.2 CCCL headers reject the MSVC traditional preprocessor:
   `fatal error C1189: MSVC/cl.exe with traditional preprocessor is used ... pass /Zc:preprocessor`.
   Fixed with `-Xcompiler /Zc:preprocessor`.
2. Windows/Python headers define `small` as `char` (`rpcndr.h`), corrupting
   identifiers inside torch's CUDA headers
   (`CUDACachingAllocator.h: invalid combination of type specifiers`).
   Fixed by `#undef small` (and `min`/`max`) before the CUDA headers, and by
   keeping the `.cu` free of PyTorch headers.

No incompatible-version failure occurred beyond that: CUDA 13.2 nvcc built an
extension that runs fine against the cu128 torch runtime.

## Correctness (B=8, S=512, N=512, eps=1e-5)

Reference: eager PyTorch `r = x + res; r * rsqrt(mean(r^2)+eps) * w`
(forward), autograd on the fp32 expression (backward).

| dtype | forward max abs diff | dx max abs diff | dw max abs diff |
|---|---|---|---|
| fp32 | 1.907e-06 | 1.431e-06 | 1.068e-04 |
| bf16 | 3.121e-02 | 2.814e-02 | 6.104e-05 |

bf16 notes: the forward diff is measured against the fp32-computed reference
followed by bf16 rounding. `max |ref| = 12.81`, relative error at the maximum
is 3.9e-03 (~2^-8, i.e. bf16 output quantization), mean abs diff 8.4e-04.
Against a fully bf16-native eager expression the diff is 1.250e-01 (eager does
more intermediate bf16 rounding). dw is accumulated in fp32, hence its small
error.

## Benchmark (RTX 3060, 200 iters after 50 warmup, CUDA events)

B=8, S=512, N=512 (50m model `d_model`), 4096 tokens per iteration.

| dtype | path | eager (ms) | fused (ms) | speedup | fused tok/s |
|---|---|---|---|---|---|
| fp32 | forward | 0.5235 | 0.2208 | **2.37x** | 18.55M |
| fp32 | forward+backward | 1.8598 | 0.4654 | **4.00x** | 8.80M |
| bf16 | forward | 0.2511 | 0.1325 | **1.89x** | 30.90M |
| bf16 | forward+backward | 0.9593 | 0.3358 | **2.86x** | 12.20M |

These are the only configurations measured; no other speedups are claimed.
At benchmark time the GPU had only desktop applications on it (no compute
process); I ran no concurrent GPU work.
