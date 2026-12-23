// Fused RoPE (rotary position embedding) forward/backward - saf CUDA.
//
//   ileri: y  = x*cos + rotate_half(x)*sin
//   geri : dx = dy*cos - rotate_half(dy)*sin
//
// cos/sin yarilari tekrarlanmis bicimde gelir ([..., T, D]; ilk ve ikinci
// yarim ayni degerler). Her thread bir (x1, x2) ciftini isler: iki okuma, iki
// yazma - torch'taki ~6 ayri elementwise gecis yerine tek gecis.
// Tum matematik fp32'de biriktirilir, depolama fp32/bf16 olabilir.

#include "fused_rope.h"

#include <cuda_bf16.h>

namespace {

template <typename T>
__device__ __forceinline__ float to_f(T v);
template <>
__device__ __forceinline__ float to_f<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_f(float v);
template <>
__device__ __forceinline__ float from_f<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

// row = (b*H + h)*T + t; cos/sin indeksi t*D + pair (yarilar tekrarli).
template <typename T>
__global__ void rope_fwd_kernel(const T* __restrict__ x, const T* __restrict__ cos,
                               const T* __restrict__ sin, T* __restrict__ y,
                               long long total_pairs, int half, int dim, int seq) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total_pairs;
         i += stride) {
        const long long row = i / half;
        const int pair = (int)(i - row * half);
        const int t = (int)(row % seq);
        const long long base = row * dim;
        const long long cs = (long long)t * dim + pair;
        const float c = to_f(cos[cs]);
        const float s = to_f(sin[cs]);
        const float x1 = to_f(x[base + pair]);
        const float x2 = to_f(x[base + pair + half]);
        y[base + pair] = from_f<T>(x1 * c - x2 * s);
        y[base + pair + half] = from_f<T>(x2 * c + x1 * s);
    }
}

template <typename T>
__global__ void rope_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ cos,
                                const T* __restrict__ sin, T* __restrict__ dx,
                                long long total_pairs, int half, int dim, int seq) {
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total_pairs;
         i += stride) {
        const long long row = i / half;
        const int pair = (int)(i - row * half);
        const int t = (int)(row % seq);
        const long long base = row * dim;
        const long long cs = (long long)t * dim + pair;
        const float c = to_f(cos[cs]);
        const float s = to_f(sin[cs]);
        const float g1 = to_f(dy[base + pair]);
        const float g2 = to_f(dy[base + pair + half]);
        dx[base + pair] = from_f<T>(g1 * c + g2 * s);
        dx[base + pair + half] = from_f<T>(g2 * c - g1 * s);
    }
}

constexpr int kThreads = 256;
constexpr long long kMaxBlocks = 65535;

inline long long grid_blocks(long long work) {
    const long long blocks = (work + kThreads - 1) / kThreads;
    return blocks > kMaxBlocks ? kMaxBlocks : (blocks < 1 ? 1 : blocks);
}

template <typename T>
void forward_impl(const void* x, const void* cos, const void* sin, void* y,
                  int rows, int seq, int dim, cudaStream_t stream) {
    const long long total_pairs = (long long)rows * (dim / 2);
    rope_fwd_kernel<T><<<(unsigned)grid_blocks(total_pairs), kThreads, 0, stream>>>(
        static_cast<const T*>(x), static_cast<const T*>(cos), static_cast<const T*>(sin),
        static_cast<T*>(y), total_pairs, dim / 2, dim, seq);
}

template <typename T>
void backward_impl(const void* dy, const void* cos, const void* sin, void* dx,
                   int rows, int seq, int dim, cudaStream_t stream) {
    const long long total_pairs = (long long)rows * (dim / 2);
    rope_bwd_kernel<T><<<(unsigned)grid_blocks(total_pairs), kThreads, 0, stream>>>(
        static_cast<const T*>(dy), static_cast<const T*>(cos), static_cast<const T*>(sin),
        static_cast<T*>(dx), total_pairs, dim / 2, dim, seq);
}

}  // namespace

void fused_rope_forward_launch(const void* x, const void* cos, const void* sin, void* y,
                              int rows, int seq, int dim, int dtype_tag,
                              cudaStream_t stream) {
    if (dtype_tag == kRopeDtypeFloat) {
        forward_impl<float>(x, cos, sin, y, rows, seq, dim, stream);
    } else {
        forward_impl<__nv_bfloat16>(x, cos, sin, y, rows, seq, dim, stream);
    }
}

void fused_rope_backward_launch(const void* dy, const void* cos, const void* sin, void* dx,
                               int rows, int seq, int dim, int dtype_tag,
                               cudaStream_t stream) {
    if (dtype_tag == kRopeDtypeFloat) {
        backward_impl<float>(dy, cos, sin, dx, rows, seq, dim, stream);
    } else {
        backward_impl<__nv_bfloat16>(dy, cos, sin, dx, rows, seq, dim, stream);
    }
}
