#pragma once

#include <cuda_runtime.h>

// Plain-CUDA launch API shared between fused_rmsnorm.cu (kernels) and
// fused_rmsnorm.cpp (torch bindings). No PyTorch headers here so the .cu file
// stays pure CUDA.

// dtype_tag: 0 = float32, 1 = bfloat16
constexpr int kDtypeFloat = 0;
constexpr int kDtypeBFloat16 = 1;

// residual may be nullptr (then r = x).
void fused_residual_rmsnorm_forward_launch(
    const void* x,
    const void* residual,
    const void* weight,
    void* y,
    float* rr,
    float* rstd,
    int rows,
    int N,
    float eps,
    int dtype_tag,
    cudaStream_t stream);

void fused_rmsnorm_backward_launch(
    const void* dy,
    const float* rr,
    const void* weight,
    const float* rstd,
    void* dx,
    float* dw,
    int rows,
    int N,
    int dtype_tag,
    cudaStream_t stream);
