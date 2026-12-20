// Fused residual-add + RMSNorm forward/backward CUDA kernels.
//
// Forward:  r = x + residual;  y = r * rsqrt(mean(r^2) + eps) * weight
// Backward: g = dy * weight
//           dx = rstd * (g - rstd^2 * mean(g * r) * r)
//           dweight = sum_rows(dy * r * rstd)
//
// All math is accumulated in fp32 regardless of the storage dtype
// (fp32 or bf16). This file is pure CUDA: no PyTorch headers.

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include "fused_rmsnorm.h"

namespace {

// ---------------------------------------------------------------------------
// dtype conversion helpers
// ---------------------------------------------------------------------------
template <typename T>
struct Cvt;

template <>
struct Cvt<float> {
    __device__ __forceinline__ static float to(float v) { return v; }
    __device__ __forceinline__ static float from(float v) { return v; }
};

template <>
struct Cvt<__nv_bfloat16> {
    __device__ __forceinline__ static float to(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from(float v) { return __float2bfloat16(v); }
};

// ---------------------------------------------------------------------------
// block-wide sum reduction (fp32)
// ---------------------------------------------------------------------------
template <int BLOCK>
__device__ __forceinline__ float block_reduce_sum(float val, float* shared) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    constexpr int NWARPS = BLOCK / 32;
    if (lane == 0) shared[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < NWARPS) ? shared[lane] : 0.f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, off);
        }
        if (lane == 0) shared[0] = val;
    }
    __syncthreads();
    return shared[0];
}

// ---------------------------------------------------------------------------
// forward kernel: one block per row
// shared layout: [N floats for r] [BLOCK floats for reduction]
// ---------------------------------------------------------------------------
template <typename T, int BLOCK>
__global__ void fused_residual_rmsnorm_fwd_kernel(
    const T* __restrict__ x,
    const T* __restrict__ residual,  // may be null
    const T* __restrict__ weight,
    T* __restrict__ y,
    float* __restrict__ rr,
    float* __restrict__ rstd_out,
    int N,
    float eps) {
    extern __shared__ float smem[];
    float* s_r = smem;
    float* s_red = smem + N;

    const int row = blockIdx.x;
    const long long base = (long long)row * N;

    float ss = 0.f;
    for (int i = threadIdx.x; i < N; i += BLOCK) {
        float v = Cvt<T>::to(x[base + i]);
        if (residual != nullptr) {
            v += Cvt<T>::to(residual[base + i]);
        }
        s_r[i] = v;
        rr[base + i] = v;
        ss = fmaf(v, v, ss);
    }

    const float total = block_reduce_sum<BLOCK>(ss, s_red);
    const float rstd = rsqrtf(total / (float)N + eps);
    if (threadIdx.x == 0) {
        rstd_out[row] = rstd;
    }

    for (int i = threadIdx.x; i < N; i += BLOCK) {
        y[base + i] = Cvt<T>::from(s_r[i] * rstd * Cvt<T>::to(weight[i]));
    }
}

// ---------------------------------------------------------------------------
// backward kernel (dx): one block per row
// shared layout: [N floats for r] [BLOCK floats for reduction]
// ---------------------------------------------------------------------------
template <typename T, int BLOCK>
__global__ void fused_rmsnorm_bwd_kernel(
    const T* __restrict__ dy,
    const float* __restrict__ rr,
    const T* __restrict__ weight,
    const float* __restrict__ rstd_in,
    T* __restrict__ dx,
    int N) {
    extern __shared__ float smem[];
    float* s_r = smem;
    float* s_red = smem + N;

    const int row = blockIdx.x;
    const long long base = (long long)row * N;
    const float rstd = rstd_in[row];

    float dot = 0.f;
    for (int i = threadIdx.x; i < N; i += BLOCK) {
        const float r = rr[base + i];
        s_r[i] = r;
        const float g = Cvt<T>::to(dy[base + i]) * Cvt<T>::to(weight[i]);
        dot = fmaf(g, r, dot);
    }

    const float total = block_reduce_sum<BLOCK>(dot, s_red);
    const float mean = total / (float)N;
    const float c = rstd * rstd * mean;

    for (int i = threadIdx.x; i < N; i += BLOCK) {
        const float g = Cvt<T>::to(dy[base + i]) * Cvt<T>::to(weight[i]);
        dx[base + i] = Cvt<T>::from(rstd * (g - c * s_r[i]));
    }
}

// ---------------------------------------------------------------------------
// dweight kernel: column-wise reduction over rows.
// Each block accumulates ROWS_PER_BLOCK rows in shared memory and flushes
// once per element with atomicAdd.
// ---------------------------------------------------------------------------
template <typename T, int BLOCK, int ROWS_PER_BLOCK>
__global__ void fused_rmsnorm_dw_kernel(
    const T* __restrict__ dy,
    const float* __restrict__ rr,
    const float* __restrict__ rstd,
    float* __restrict__ dw,
    int N,
    int rows) {
    extern __shared__ float sh[];  // N floats
    for (int i = threadIdx.x; i < N; i += BLOCK) {
        sh[i] = 0.f;
    }
    __syncthreads();

    const int r0 = blockIdx.x * ROWS_PER_BLOCK;
    int r1 = r0 + ROWS_PER_BLOCK;
    if (r1 > rows) r1 = rows;
    for (int row = r0; row < r1; ++row) {
        const float rs = rstd[row];
        const long long base = (long long)row * N;
        for (int i = threadIdx.x; i < N; i += BLOCK) {
            sh[i] += Cvt<T>::to(dy[base + i]) * rr[base + i] * rs;
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < N; i += BLOCK) {
        atomicAdd(&dw[i], sh[i]);
    }
}

constexpr int kBlock = 256;
constexpr int kRowsPerBlockDw = 32;

template <typename T>
void forward_impl(
    const void* x,
    const void* residual,
    const void* weight,
    void* y,
    float* rr,
    float* rstd,
    int rows,
    int N,
    float eps,
    cudaStream_t stream) {
    const size_t smem = (size_t)(N + kBlock) * sizeof(float);
    fused_residual_rmsnorm_fwd_kernel<T, kBlock><<<rows, kBlock, smem, stream>>>(
        static_cast<const T*>(x),
        static_cast<const T*>(residual),
        static_cast<const T*>(weight),
        static_cast<T*>(y),
        rr,
        rstd,
        N,
        eps);
}

template <typename T>
void backward_impl(
    const void* dy,
    const float* rr,
    const void* weight,
    const float* rstd,
    void* dx,
    float* dw,
    int rows,
    int N,
    cudaStream_t stream) {
    const size_t smem = (size_t)(N + kBlock) * sizeof(float);
    fused_rmsnorm_bwd_kernel<T, kBlock><<<rows, kBlock, smem, stream>>>(
        static_cast<const T*>(dy),
        rr,
        static_cast<const T*>(weight),
        rstd,
        static_cast<T*>(dx),
        N);

    const int dw_blocks = (rows + kRowsPerBlockDw - 1) / kRowsPerBlockDw;
    const size_t dw_smem = (size_t)N * sizeof(float);
    fused_rmsnorm_dw_kernel<T, kBlock, kRowsPerBlockDw><<<dw_blocks, kBlock, dw_smem, stream>>>(
        static_cast<const T*>(dy),
        rr,
        rstd,
        dw,
        N,
        rows);
}

}  // namespace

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
    cudaStream_t stream) {
    if (dtype_tag == kDtypeFloat) {
        forward_impl<float>(x, residual, weight, y, rr, rstd, rows, N, eps, stream);
    } else {
        forward_impl<__nv_bfloat16>(x, residual, weight, y, rr, rstd, rows, N, eps, stream);
    }
}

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
    cudaStream_t stream) {
    if (dtype_tag == kDtypeFloat) {
        backward_impl<float>(dy, rr, weight, rstd, dx, dw, rows, N, stream);
    } else {
        backward_impl<__nv_bfloat16>(dy, rr, weight, rstd, dx, dw, rows, N, stream);
    }
}
