# Bozkurt CUDA engine

Shared, reusable CUDA kernel infrastructure for the Bozkurt project.

The kernels are pure CUDA C++ (no PyTorch headers). Everything crosses one C
ABI header, `include/bozkurt_cuda.h`, which is consumed by:

* the PyTorch extension (`bindings/bozkurt_cuda_ext.cpp` -> `bozkurt_cuda_ext`),
* the Rust crate (`rust/`, hand-written `extern "C"`, no cudarc/bindgen).

## Layout

```
native/cuda/engine/
  include/bozkurt_cuda.h          C ABI: dtype, status, ctx, workspace, SwiGLU
  src/bozkurt_cuda_device.cuh    device helpers (vector I/O, math, reductions)
  src/bozkurt_cuda_common.cu     status strings, device/SM check, errors
  src/bozkurt_workspace.cu       grow-only reusable workspace manager
  src/bozkurt_swiglu.cu          fused SwiGLU forward/backward kernels
  bindings/bozkurt_cuda_ext.cpp  PyTorch/pybind binding (torch headers here only)
  rust/                          minimal FFI crate (build.rs links the C ABI)
  build.ps1                      nvcc + cl + lib + link build
  bench.py                       torch/ninja build + correctness + benchmark
  run_bench.ps1                  wrapper for bench.py
```

## API summary

* `bozkurt_ctx { stream, workspace, workspace_size }` is passed to every
  launch: the stream is explicit, nothing is global.
* `bozkurt_status` is returned by every entry point (`BOZKURT_OK` on success).
* `bozkurt_dtype` covers fp32 / fp16 / bf16.
* `bozkurt_workspace_*` manages one grow-only GPU buffer per handle
  (`reserve` never allocates when capacity is sufficient). Not thread safe.
* `bozkurt_check_device` queries `cudaGetDeviceProperties` and rejects SM < 80.
* `bozkurt_swiglu_forward(ctx, gate, up, out, rows, n, dtype)`
* `bozkurt_swiglu_backward(ctx, dout, gate, up, dgate, dup, rows, n, dtype)`

## SwiGLU kernel design

Forward: `out = silu(gate) * up`, `silu(x) = x * sigmoid(x)`.

Backward, with `s = sigmoid(gate)`:

```
dgate = dout * up   * s * (1 + gate * (1 - s))
dup   = dout * gate * s
```

* All math is fp32 regardless of storage dtype; only loads/stores are
  fp16/bf16.
* 16-byte vector I/O: `float4` for fp32, `uint4` (8 lanes) for fp16/bf16.
  Selected at compile time with `#if __CUDA_ARCH__ >= 800`
  (`BOZKURT_ARCH_VECTOR_IO` in `bozkurt_cuda_device.cuh`); a scalar path is
  kept for older archs and for unaligned / non-divisible shapes.
* Grid-stride 1-D launch, 256 threads/block.
* `warp_sum` / `block_sum` shuffle reductions are provided in the device
  header for future kernels; SwiGLU itself is element-wise and needs no
  reduction.

## Builds

Windows, nvcc 13.2, MSVC, RTX 3060 (SM86 primary):

```powershell
powershell -ExecutionPolicy Bypass -File native\cuda\engine\build.ps1
```

This produces `build\bozkurt_cuda_ext.pyd`, `build\bozkurt_cuda.lib` and the
`build\obj\*.o` objects. Embedded SMs: 80, 86, 89, 90 (+ PTX 90), so the code
compiles for all of them while SM86 is what actually runs here.

Python/ninja build and GPU benchmark (later, needs the GPU):

```powershell
powershell -ExecutionPolicy Bypass -File native\cuda\engine\run_bench.ps1
```
