// Internal device-side helpers shared by the engine kernels.
// Pure CUDA C++: included only from .cu translation units.
#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// Ampere and newer: 16-byte vector I/O is the fast path.
#define BOZKURT_ARCH_VECTOR_IO 1
#else
// Kept so the code still compiles for older archs even though this build
// only embeds SM80+.
#define BOZKURT_ARCH_VECTOR_IO 0
#endif

namespace bk {

// ---------------------------------------------------------------------------
// dtype traits: storage type -> 16-byte vector type + conversion to fp32
// ---------------------------------------------------------------------------
template <typename T>
struct VecTraits;

template <>
struct VecTraits<float> {
    using Vec = float4;
    static constexpr int kPerVec = 4;
    __device__ __forceinline__ static float to_float(float v) { return v; }
    __device__ __forceinline__ static float from_float(float v) { return v; }
};

template <>
struct VecTraits<__half> {
    using Vec = uint4;  // 8 x 16-bit
    static constexpr int kPerVec = 8;
    __device__ __forceinline__ static float to_float(__half v) { return __half2float(v); }
    __device__ __forceinline__ static __half from_float(float v) { return __float2half_rn(v); }
};

template <>
struct VecTraits<__nv_bfloat16> {
    using Vec = uint4;  // 8 x 16-bit
    static constexpr int kPerVec = 8;
    __device__ __forceinline__ static float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_float(float v) { return __float2bfloat16(v); }
};

template <typename T>
union VecPack {
    typename VecTraits<T>::Vec raw;
    T vals[VecTraits<T>::kPerVec];
};

// 16-byte aligned vector load/store. Callers guarantee alignment.
template <typename T>
__device__ __forceinline__ void load_vec(const T* __restrict__ p, VecPack<T>& out) {
#if BOZKURT_ARCH_VECTOR_IO
    out.raw = *reinterpret_cast<const typename VecTraits<T>::Vec*>(p);
#else
#pragma unroll
    for (int i = 0; i < VecTraits<T>::kPerVec; ++i) out.vals[i] = p[i];
#endif
}

template <typename T>
__device__ __forceinline__ void store_vec(T* __restrict__ p, const VecPack<T>& in) {
#if BOZKURT_ARCH_VECTOR_IO
    *reinterpret_cast<typename VecTraits<T>::Vec*>(p) = in.raw;
#else
#pragma unroll
    for (int i = 0; i < VecTraits<T>::kPerVec; ++i) p[i] = in.vals[i];
#endif
}

// ---------------------------------------------------------------------------
// math
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sigmoid(float x) {
#if defined(__CUDA_FAST_MATH__)
    return 1.0f / (1.0f + __expf(-x));
#else
    return 1.0f / (1.0f + expf(-x));
#endif
}

__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

// d/dx silu(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))
__device__ __forceinline__ float silu_grad(float x, float s) {
    return s * (1.0f + x * (1.0f - s));
}

// ---------------------------------------------------------------------------
// warp / block reductions (reusable for future kernels that need them)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// `scratch` needs at least BLOCK/32 floats.
template <int BLOCK>
__device__ __forceinline__ float block_sum(float v, float* scratch) {
    constexpr int NWARPS = BLOCK / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < NWARPS) ? scratch[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
}

}  // namespace bk
