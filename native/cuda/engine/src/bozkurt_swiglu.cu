// Fused SwiGLU forward/backward CUDA kernels.
//
//   forward :  out   = silu(gate) * up
//   backward:  dgate = dout * up   * silu'(gate)
//              dup   = dout * silu(gate)
//
// Storage can be fp32/fp16/bf16; all arithmetic is fp32. The fast path uses
// 16-byte vector loads (float4 / uint4) and is selected at compile time from
// __CUDA_ARCH__ (SM80+). A scalar path handles unaligned or non-divisible
// shapes. Pure CUDA: no PyTorch headers.

#include <cuda_runtime.h>
#include <cstdint>

#include "bozkurt_cuda.h"
#include "bozkurt_cuda_device.cuh"

namespace {

constexpr int kBlock = 256;

inline int grid_blocks(int64_t work, int block) {
    if (work <= 0) return 1;
    int64_t blocks = (work + block - 1) / block;
    constexpr int64_t kMaxBlocks = 65535;
    if (blocks > kMaxBlocks) blocks = kMaxBlocks;
    return static_cast<int>(blocks);
}

bozkurt_status from_cuda(cudaError_t err) {
    if (err == cudaSuccess) return BOZKURT_OK;
    if (err == cudaErrorMemoryAllocation) return BOZKURT_ERR_NO_MEMORY;
    return BOZKURT_ERR_CUDA;
}

bozkurt_status validate_shape(int64_t rows, int64_t n, bozkurt_dtype dtype) {
    if (rows <= 0 || n <= 0) return BOZKURT_ERR_INVALID_ARG;
    if (bozkurt_dtype_size(dtype) == 0) return BOZKURT_ERR_UNSUPPORTED_DTYPE;
    // rows * n must fit in int64.
    if (static_cast<uint64_t>(rows) > static_cast<uint64_t>(INT64_MAX) / static_cast<uint64_t>(n)) {
        return BOZKURT_ERR_INVALID_ARG;
    }
    return BOZKURT_OK;
}

bozkurt_status validate_buffers(
    const void* a, const void* b, const void* c, int64_t rows, int64_t n, bozkurt_dtype dtype) {
    if (a == nullptr || b == nullptr || c == nullptr) return BOZKURT_ERR_INVALID_ARG;
    return validate_shape(rows, n, dtype);
}

// ---------------------------------------------------------------------------
// forward kernels
// ---------------------------------------------------------------------------
template <typename T, int BLOCK>
__global__ void swiglu_forward_vec_kernel(
    const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ out, int64_t num_vec) {
    using Tr = bk::VecTraits<T>;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_vec;
         i += stride) {
        const int64_t base = i * Tr::kPerVec;
        bk::VecPack<T> g, u, o;
        bk::load_vec<T>(gate + base, g);
        bk::load_vec<T>(up + base, u);
#pragma unroll
        for (int k = 0; k < Tr::kPerVec; ++k) {
            const float gf = Tr::to_float(g.vals[k]);
            const float uf = Tr::to_float(u.vals[k]);
            o.vals[k] = Tr::from_float(bk::silu(gf) * uf);
        }
        bk::store_vec<T>(out + base, o);
    }
}

template <typename T, int BLOCK>
__global__ void swiglu_forward_scalar_kernel(
    const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ out, int64_t total) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += stride) {
        const float gf = bk::VecTraits<T>::to_float(gate[i]);
        const float uf = bk::VecTraits<T>::to_float(up[i]);
        out[i] = bk::VecTraits<T>::from_float(bk::silu(gf) * uf);
    }
}

// ---------------------------------------------------------------------------
// backward kernels
// ---------------------------------------------------------------------------
template <typename T, int BLOCK>
__global__ void swiglu_backward_vec_kernel(
    const T* __restrict__ dout,
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ dgate,
    T* __restrict__ dup,
    int64_t num_vec) {
    using Tr = bk::VecTraits<T>;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < num_vec;
         i += stride) {
        const int64_t base = i * Tr::kPerVec;
        bk::VecPack<T> d, g, u, dg, du;
        bk::load_vec<T>(dout + base, d);
        bk::load_vec<T>(gate + base, g);
        bk::load_vec<T>(up + base, u);
#pragma unroll
        for (int k = 0; k < Tr::kPerVec; ++k) {
            const float df = Tr::to_float(d.vals[k]);
            const float gf = Tr::to_float(g.vals[k]);
            const float uf = Tr::to_float(u.vals[k]);
            const float s = bk::sigmoid(gf);
            dg.vals[k] = Tr::from_float(df * uf * bk::silu_grad(gf, s));
            du.vals[k] = Tr::from_float(df * (gf * s));
        }
        bk::store_vec<T>(dgate + base, dg);
        bk::store_vec<T>(dup + base, du);
    }
}

template <typename T, int BLOCK>
__global__ void swiglu_backward_scalar_kernel(
    const T* __restrict__ dout,
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ dgate,
    T* __restrict__ dup,
    int64_t total) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += stride) {
        const float df = bk::VecTraits<T>::to_float(dout[i]);
        const float gf = bk::VecTraits<T>::to_float(gate[i]);
        const float uf = bk::VecTraits<T>::to_float(up[i]);
        const float s = bk::sigmoid(gf);
        dgate[i] = bk::VecTraits<T>::from_float(df * uf * bk::silu_grad(gf, s));
        dup[i] = bk::VecTraits<T>::from_float(df * (gf * s));
    }
}

// ---------------------------------------------------------------------------
// host-side launchers
// ---------------------------------------------------------------------------
template <typename T>
inline bool divisible_by_vec(int64_t n) {
    return n % bk::VecTraits<T>::kPerVec == 0;
}

inline bool aligned16(const void* p) {
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

template <typename T>
bozkurt_status launch_forward(
    const void* gate, const void* up, void* out, int64_t rows, int64_t n, cudaStream_t stream) {
    const T* g = static_cast<const T*>(gate);
    const T* u = static_cast<const T*>(up);
    T* o = static_cast<T*>(out);

    if (divisible_by_vec<T>(n) && aligned16(gate) && aligned16(up) && aligned16(out)) {
        const int64_t work = rows * (n / bk::VecTraits<T>::kPerVec);
        const int blocks = grid_blocks(work, kBlock);
        swiglu_forward_vec_kernel<T, kBlock><<<blocks, kBlock, 0, stream>>>(g, u, o, work);
    } else {
        const int64_t work = rows * n;
        const int blocks = grid_blocks(work, kBlock);
        swiglu_forward_scalar_kernel<T, kBlock><<<blocks, kBlock, 0, stream>>>(g, u, o, work);
    }
    return from_cuda(cudaGetLastError());
}

template <typename T>
bozkurt_status launch_backward(
    const void* dout,
    const void* gate,
    const void* up,
    void* dgate,
    void* dup,
    int64_t rows,
    int64_t n,
    cudaStream_t stream) {
    const T* d = static_cast<const T*>(dout);
    const T* g = static_cast<const T*>(gate);
    const T* u = static_cast<const T*>(up);
    T* dg = static_cast<T*>(dgate);
    T* du = static_cast<T*>(dup);

    if (divisible_by_vec<T>(n) && aligned16(dout) && aligned16(gate) && aligned16(up) &&
        aligned16(dgate) && aligned16(dup)) {
        const int64_t work = rows * (n / bk::VecTraits<T>::kPerVec);
        const int blocks = grid_blocks(work, kBlock);
        swiglu_backward_vec_kernel<T, kBlock><<<blocks, kBlock, 0, stream>>>(d, g, u, dg, du, work);
    } else {
        const int64_t work = rows * n;
        const int blocks = grid_blocks(work, kBlock);
        swiglu_backward_scalar_kernel<T, kBlock><<<blocks, kBlock, 0, stream>>>(d, g, u, dg, du, work);
    }
    return from_cuda(cudaGetLastError());
}

}  // namespace

extern "C" {

bozkurt_status bozkurt_swiglu_forward(
    const bozkurt_ctx* ctx,
    const void* gate,
    const void* up,
    void* out,
    int64_t rows,
    int64_t n,
    bozkurt_dtype dtype) {
    const bozkurt_status st = validate_buffers(gate, up, out, rows, n, dtype);
    if (st != BOZKURT_OK) return st;
    const cudaStream_t stream = ctx != nullptr ? ctx->stream : nullptr;

    switch (dtype) {
        case BOZKURT_DTYPE_FP32: return launch_forward<float>(gate, up, out, rows, n, stream);
        case BOZKURT_DTYPE_FP16: return launch_forward<__half>(gate, up, out, rows, n, stream);
        case BOZKURT_DTYPE_BF16:
            return launch_forward<__nv_bfloat16>(gate, up, out, rows, n, stream);
        default: return BOZKURT_ERR_UNSUPPORTED_DTYPE;
    }
}

bozkurt_status bozkurt_swiglu_backward(
    const bozkurt_ctx* ctx,
    const void* dout,
    const void* gate,
    const void* up,
    void* dgate,
    void* dup,
    int64_t rows,
    int64_t n,
    bozkurt_dtype dtype) {
    bozkurt_status st = validate_buffers(dout, gate, up, rows, n, dtype);
    if (st != BOZKURT_OK) return st;
    if (dgate == nullptr || dup == nullptr) return BOZKURT_ERR_INVALID_ARG;
    const cudaStream_t stream = ctx != nullptr ? ctx->stream : nullptr;

    switch (dtype) {
        case BOZKURT_DTYPE_FP32:
            return launch_backward<float>(dout, gate, up, dgate, dup, rows, n, stream);
        case BOZKURT_DTYPE_FP16:
            return launch_backward<__half>(dout, gate, up, dgate, dup, rows, n, stream);
        case BOZKURT_DTYPE_BF16:
            return launch_backward<__nv_bfloat16>(dout, gate, up, dgate, dup, rows, n, stream);
        default: return BOZKURT_ERR_UNSUPPORTED_DTYPE;
    }
}

}  // extern "C"
