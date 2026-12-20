// WKV-7 (RWKV-7 time-mix) forward/backward CUDA kernels.
//
// Derived from BlinkDL/RWKV-LM, RWKV-v7/train_temp/cuda/rwkv7_clampw.cu
//   Copyright (c) BlinkDL and the RWKV-LM contributors
//   Licensed under the Apache License, Version 2.0 (the "License");
//   you may not use this file except in compliance with the License.
//   A copy of the License is in native/cuda/engine/licenses/APACHE-2.0.txt.
//
// THIS FILE HAS BEEN MODIFIED by the Bozkurt project
// (Copyright 2026 Alican Ozturk and Mehmet Arda Suzer). Changes:
//   * rewritten around the Bozkurt C ABI: bozkurt_ctx stream, bozkurt_status
//     return values, no torch/ATen headers,
//   * runtime chunk length and runtime N dispatch (64/128) instead of the
//     _CHUNK_LEN_ / _N_ compile-time macros,
//   * fp32/fp16/bf16 storage through the bozkurt_cuda_device.cuh traits
//     (all arithmetic stays fp32),
//   * optional state in/out (forward) and ds_out/ds_in (backward), plus an
//     sa-optional forward,
//   * explicit shape/dtype/overflow/alignment validation,
//   * B > 1 works in every variant (upstream's demo limited state kernels
//     to B == 1).
//
// Nothing was copied from RWKV-CUDA (github.com/BlinkDL/RWKV-CUDA): that
// repository carries no license, so it was only read as a behaviour
// reference. The state-carrying variants here are our own extension of the
// Apache-2.0 kernel above.

#include <cuda_runtime.h>

#include <cstdint>

#include "bozkurt_cuda.h"
#include "bozkurt_cuda_device.cuh"

namespace {

constexpr float kWScale = -0.6065306597f;  // -exp(-0.5)

// w = exp(W_SCALE * sigmoid(w_raw)): log decay in [0.545, 1].
__device__ __forceinline__ float wkv7_decay(float w_raw) {
    return expf(kWScale * bk::sigmoid(w_raw));
}

template <typename T>
__device__ __forceinline__ float load_f(const T* p) {
    return bk::VecTraits<T>::to_float(*p);
}

template <typename T>
__device__ __forceinline__ void store_f(T* p, float v) {
    *p = bk::VecTraits<T>::from_float(v);
}

bozkurt_status from_cuda(cudaError_t err) {
    if (err == cudaSuccess) return BOZKURT_OK;
    if (err == cudaErrorMemoryAllocation) return BOZKURT_ERR_NO_MEMORY;
    return BOZKURT_ERR_CUDA;
}

// ---------------------------------------------------------------------------
// forward: token-ordered scan, optional state in/out, chunk checkpoints
// ---------------------------------------------------------------------------
// One block per (head, batch) with N threads; thread i owns row i of S.
template <typename T, int N>
__launch_bounds__(N, 2)
__global__ void wkv7_forward_kernel(
    const int seq_len, const int H, const int chunk_len,
    const T* __restrict__ r_, const T* __restrict__ w_,
    const T* __restrict__ k_, const T* __restrict__ v_,
    const T* __restrict__ a_, const T* __restrict__ b_,
    T* __restrict__ y_, float* __restrict__ sa_, float* __restrict__ s_ckpt,
    const float* __restrict__ s_in, float* __restrict__ s_out) {
    const int bb = blockIdx.y;
    const int hh = blockIdx.x;
    const int i = threadIdx.x;
    const int64_t bh = static_cast<int64_t>(bb) * H + hh;

    float state[N];
    if (s_in != nullptr) {
        const float* row = s_in + bh * N * N + static_cast<int64_t>(i) * N;
#pragma unroll
        for (int j = 0; j < N; ++j) state[j] = row[j];
    } else {
#pragma unroll
        for (int j = 0; j < N; ++j) state[j] = 0.0f;
    }

    float* ckpt = nullptr;
    if (s_ckpt != nullptr) {
        const int64_t nchunks = seq_len / chunk_len;
        ckpt = s_ckpt + bh * nchunks * N * N;
    }

    __shared__ float sr[N], sw[N], sk[N], sa[N], sb[N];

    for (int t = 0; t < seq_len; ++t) {
        const int64_t idx = (static_cast<int64_t>(bb) * seq_len + t) * H * N +
                            static_cast<int64_t>(hh) * N + i;
        __syncthreads();
        sr[i] = load_f(r_ + idx);
        sw[i] = wkv7_decay(load_f(w_ + idx));
        sk[i] = load_f(k_ + idx);
        sa[i] = load_f(a_ + idx);
        sb[i] = load_f(b_ + idx);
        __syncthreads();

        float sacc = 0.0f;
#pragma unroll
        for (int j = 0; j < N; ++j) sacc += state[j] * sa[j];
        if (sa_ != nullptr) sa_[idx] = sacc;

        const float vi = load_f(v_ + idx);
        float y = 0.0f;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float s = state[j];
            s = s * sw[j] + (sacc * sb[j] + sk[j] * vi);
            y += s * sr[j];
            state[j] = s;
        }
        store_f(y_ + idx, y);

        if (ckpt != nullptr && (t + 1) % chunk_len == 0) {
            const int64_t base =
                static_cast<int64_t>(t / chunk_len) * N * N + static_cast<int64_t>(i) * N;
            float* dst = ckpt + base;
#pragma unroll
            for (int j = 0; j < N; ++j) dst[j] = state[j];
        }
    }

    if (s_out != nullptr) {
        float* row = s_out + bh * N * N + static_cast<int64_t>(i) * N;
#pragma unroll
        for (int j = 0; j < N; ++j) row[j] = state[j];
    }
}

// ---------------------------------------------------------------------------
// backward: reverse scan from the chunk checkpoints
// ---------------------------------------------------------------------------
// stateT = S^T (row i read from checkpoint), dstate = dL/dS,
// dstateT = dL/dS^T. ds_out/ds_in are optional state-boundary gradients.
template <typename T, int N>
__launch_bounds__(N, 2)
__global__ void wkv7_backward_kernel(
    const int seq_len, const int H, const int chunk_len,
    const T* __restrict__ r_, const T* __restrict__ w_,
    const T* __restrict__ k_, const T* __restrict__ v_,
    const T* __restrict__ a_, const T* __restrict__ b_,
    const T* __restrict__ dy_,
    const float* __restrict__ sa_, const float* __restrict__ s_ckpt,
    T* __restrict__ dr_, T* __restrict__ dw_, T* __restrict__ dk_,
    T* __restrict__ dv_, T* __restrict__ da_, T* __restrict__ db_,
    const float* __restrict__ ds_out, float* __restrict__ ds_in) {
    const int bb = blockIdx.y;
    const int hh = blockIdx.x;
    const int i = threadIdx.x;
    const int64_t bh = static_cast<int64_t>(bb) * H + hh;

    float stateT[N] = {0.0f};
    float dstate[N] = {0.0f};
    float dstateT[N] = {0.0f};

    if (ds_out != nullptr) {
        const float* dso = ds_out + bh * N * N;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            dstate[j] = dso[static_cast<int64_t>(i) * N + j];
            dstateT[j] = dso[static_cast<int64_t>(j) * N + i];
        }
    }

    const int64_t nchunks = seq_len / chunk_len;
    const float* ckpt = s_ckpt + bh * nchunks * N * N;

    __shared__ float sr[N], sw[N], sk[N], sv[N], sa[N], sb[N], sdy[N], ssa[N];
    __shared__ float dSb_shared[N];

    for (int t = seq_len - 1; t >= 0; --t) {
        const int64_t idx = (static_cast<int64_t>(bb) * seq_len + t) * H * N +
                            static_cast<int64_t>(hh) * N + i;
        __syncthreads();
        const float ri = load_f(r_ + idx);
        sr[i] = ri;
        const float w_sig = bk::sigmoid(load_f(w_ + idx));
        const float wi = expf(kWScale * w_sig);
        sw[i] = wi;
        const float ki = load_f(k_ + idx);
        sk[i] = ki;
        sv[i] = load_f(v_ + idx);
        const float ai = load_f(a_ + idx);
        sa[i] = ai;
        const float bi = load_f(b_ + idx);
        sb[i] = bi;
        const float dyi = load_f(dy_ + idx);
        sdy[i] = dyi;
        ssa[i] = sa_[idx];
        __syncthreads();

        if ((t + 1) % chunk_len == 0) {
            // s_ckpt is row-major S; thread i needs row i of S^T = column i
            // of S. Every thread reads one element of a contiguous row per
            // step, so the strided access is coalesced. Once per chunk only.
            const int64_t base = static_cast<int64_t>(t / chunk_len) * N * N;
            const float* m = ckpt + base;
#pragma unroll
            for (int j = 0; j < N; ++j) stateT[j] = m[static_cast<int64_t>(j) * N + i];
        }

        float dr = 0.0f;
#pragma unroll
        for (int j = 0; j < N; ++j) dr += stateT[j] * sdy[j];
        store_f(dr_ + idx, dr);

        const float iwi = 1.0f / wi;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            stateT[j] = (stateT[j] - ki * sv[j] - bi * ssa[j]) * iwi;
            dstate[j] += dyi * sr[j];
            dstateT[j] += ri * sdy[j];
        }

        float dw = 0.0f, dk = 0.0f, dv = 0.0f, db = 0.0f, dSb = 0.0f;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            dw += dstateT[j] * stateT[j];
            dk += dstateT[j] * sv[j];
            dv += dstate[j] * sk[j];
            dSb += dstate[j] * sb[j];
            db += dstateT[j] * ssa[j];
        }
        store_f(dw_ + idx, kWScale * dw * wi * w_sig * (1.0f - w_sig));
        store_f(dk_ + idx, dk);
        store_f(dv_ + idx, dv);
        store_f(db_ + idx, db);

        __syncthreads();
        dSb_shared[i] = dSb;
        __syncthreads();

        float da = 0.0f;
#pragma unroll
        for (int j = 0; j < N; ++j) da += stateT[j] * dSb_shared[j];
        store_f(da_ + idx, da);

#pragma unroll
        for (int j = 0; j < N; ++j) {
            dstate[j] = dstate[j] * sw[j] + dSb * sa[j];
            dstateT[j] = dstateT[j] * iwi + ai * dSb_shared[j];
        }
    }

    if (ds_in != nullptr) {
        float* row = ds_in + bh * N * N + static_cast<int64_t>(i) * N;
#pragma unroll
        for (int j = 0; j < N; ++j) row[j] = dstate[j];
    }
}

// ---------------------------------------------------------------------------
// host-side launchers
// ---------------------------------------------------------------------------
template <typename T, int N>
bozkurt_status launch_forward(
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b,
    void* y, void* sa, void* s_ckpt,
    const float* s_in, float* s_out,
    int64_t B, int64_t seq_len, int64_t H, int64_t chunk_len, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>(B));
    wkv7_forward_kernel<T, N><<<grid, N, 0, stream>>>(
        static_cast<int>(seq_len), static_cast<int>(H), static_cast<int>(chunk_len),
        static_cast<const T*>(r), static_cast<const T*>(w),
        static_cast<const T*>(k), static_cast<const T*>(v),
        static_cast<const T*>(a), static_cast<const T*>(b),
        static_cast<T*>(y), static_cast<float*>(sa), static_cast<float*>(s_ckpt),
        s_in, s_out);
    return from_cuda(cudaGetLastError());
}

template <typename T, int N>
bozkurt_status launch_backward(
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b, const void* dy,
    const void* sa, const void* s_ckpt,
    const float* ds_out, float* ds_in,
    void* dr, void* dw, void* dk, void* dv, void* da, void* db,
    int64_t B, int64_t seq_len, int64_t H, int64_t chunk_len, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>(B));
    wkv7_backward_kernel<T, N><<<grid, N, 0, stream>>>(
        static_cast<int>(seq_len), static_cast<int>(H), static_cast<int>(chunk_len),
        static_cast<const T*>(r), static_cast<const T*>(w),
        static_cast<const T*>(k), static_cast<const T*>(v),
        static_cast<const T*>(a), static_cast<const T*>(b),
        static_cast<const T*>(dy),
        static_cast<const float*>(sa), static_cast<const float*>(s_ckpt),
        static_cast<T*>(dr), static_cast<T*>(dw), static_cast<T*>(dk),
        static_cast<T*>(dv), static_cast<T*>(da), static_cast<T*>(db),
        ds_out, ds_in);
    return from_cuda(cudaGetLastError());
}

template <typename T>
bozkurt_status dispatch_forward(
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b,
    void* y, void* sa, void* s_ckpt,
    const float* s_in, float* s_out,
    int64_t B, int64_t seq_len, int64_t H, int64_t N, int64_t chunk_len,
    cudaStream_t stream) {
    switch (N) {
        case 64:
            return launch_forward<T, 64>(r, w, k, v, a, b, y, sa, s_ckpt, s_in, s_out,
                                        B, seq_len, H, chunk_len, stream);
        case 128:
            return launch_forward<T, 128>(r, w, k, v, a, b, y, sa, s_ckpt, s_in, s_out,
                                         B, seq_len, H, chunk_len, stream);
        default: return BOZKURT_ERR_INVALID_ARG;
    }
}

template <typename T>
bozkurt_status dispatch_backward(
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b, const void* dy,
    const void* sa, const void* s_ckpt,
    const float* ds_out, float* ds_in,
    void* dr, void* dw, void* dk, void* dv, void* da, void* db,
    int64_t B, int64_t seq_len, int64_t H, int64_t N, int64_t chunk_len,
    cudaStream_t stream) {
    switch (N) {
        case 64:
            return launch_backward<T, 64>(r, w, k, v, a, b, dy, sa, s_ckpt, ds_out,
                                         ds_in, dr, dw, dk, dv, da, db, B, seq_len, H,
                                         chunk_len, stream);
        case 128:
            return launch_backward<T, 128>(r, w, k, v, a, b, dy, sa, s_ckpt, ds_out,
                                          ds_in, dr, dw, dk, dv, da, db, B, seq_len, H,
                                          chunk_len, stream);
        default: return BOZKURT_ERR_INVALID_ARG;
    }
}

// Shared validation for the four entry points. `need_chunk` also requires
// T % chunk_len == 0 (backward reads a checkpoint at every chunk boundary).
bozkurt_status validate_wkv7(
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype, bool need_chunk) {
    const bozkurt_status st = bozkurt_wkv7_check_dims(B, T, H, N, chunk_len, dtype);
    if (st != BOZKURT_OK) return st;
    if (need_chunk && T % chunk_len != 0) return BOZKURT_ERR_INVALID_ARG;
    return BOZKURT_OK;
}

bozkurt_status validate_inputs(
    const void* const* ptrs, int count) {
    for (int i = 0; i < count; ++i) {
        if (ptrs[i] == nullptr) return BOZKURT_ERR_INVALID_ARG;
    }
    return BOZKURT_OK;
}

}  // namespace

extern "C" {

bozkurt_status bozkurt_wkv7_check_dims(
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype) {
    if (B <= 0 || T <= 0 || H <= 0 || N <= 0 || chunk_len <= 0) {
        return BOZKURT_ERR_INVALID_ARG;
    }
    if (N != 64 && N != 128) return BOZKURT_ERR_INVALID_ARG;
    const size_t dsize = bozkurt_dtype_size(dtype);
    if (dsize == 0) return BOZKURT_ERR_UNSUPPORTED_DTYPE;
    // gridDim.y (batch) and the int kernel parameters.
    if (B > 65535 || T > INT32_MAX || H > INT32_MAX || chunk_len > INT32_MAX) {
        return BOZKURT_ERR_INVALID_ARG;
    }
    // B*T*H*N elements, and their byte count, must fit in int64.
    const uint64_t b = static_cast<uint64_t>(B);
    const uint64_t t = static_cast<uint64_t>(T);
    const uint64_t h = static_cast<uint64_t>(H);
    const uint64_t n = static_cast<uint64_t>(N);
    const uint64_t max = static_cast<uint64_t>(INT64_MAX);
    if (b > max / t) return BOZKURT_ERR_INVALID_ARG;
    const uint64_t bt = b * t;
    if (bt > max / h) return BOZKURT_ERR_INVALID_ARG;
    const uint64_t bth = bt * h;
    if (bth > max / n) return BOZKURT_ERR_INVALID_ARG;
    if (bth * n > max / static_cast<uint64_t>(dsize)) return BOZKURT_ERR_INVALID_ARG;
    return BOZKURT_OK;
}

size_t bozkurt_wkv7_state_bytes(int64_t B, int64_t H, int64_t N) {
    if (B <= 0 || H <= 0 || (N != 64 && N != 128)) return 0;
    const uint64_t b = static_cast<uint64_t>(B);
    const uint64_t h = static_cast<uint64_t>(H);
    const uint64_t n = static_cast<uint64_t>(N);
    const uint64_t max = static_cast<uint64_t>(SIZE_MAX) / sizeof(float);
    if (b > max / n / n / h) return 0;
    return static_cast<size_t>(b * h * n * n * sizeof(float));
}

size_t bozkurt_wkv7_checkpoint_bytes(
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len) {
    if (B <= 0 || T <= 0 || H <= 0 || (N != 64 && N != 128) || chunk_len <= 0) return 0;
    if (T % chunk_len != 0) return 0;
    const uint64_t b = static_cast<uint64_t>(B);
    const uint64_t chunks = static_cast<uint64_t>(T / chunk_len);
    const uint64_t h = static_cast<uint64_t>(H);
    const uint64_t n = static_cast<uint64_t>(N);
    const uint64_t max = static_cast<uint64_t>(SIZE_MAX) / sizeof(float);
    if (b > max / chunks / n / n / h) return 0;
    return static_cast<size_t>(b * chunks * h * n * n * sizeof(float));
}

size_t bozkurt_wkv7_workspace_bytes(
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len) {
    // v1 keeps everything in caller-provided activations; the helper exists
    // so callers can plan for future preload / state-merge variants. It still
    // rejects invalid dimensions (the return stays 0 either way).
    (void)bozkurt_wkv7_check_dims(B, T, H, N, chunk_len, BOZKURT_DTYPE_FP32);
    return 0;
}

bozkurt_status bozkurt_wkv7_forward(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b,
    void* y, void* sa, void* s_ckpt,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype) {
    bozkurt_status st = validate_wkv7(
        B, T, H, N, chunk_len, dtype, s_ckpt != nullptr);
    if (st != BOZKURT_OK) return st;
    const void* const inputs[] = {r, w, k, v, a, b};
    if ((st = validate_inputs(inputs, 6)) != BOZKURT_OK) return st;
    if (y == nullptr) return BOZKURT_ERR_INVALID_ARG;
    const cudaStream_t stream = ctx != nullptr ? ctx->stream : nullptr;

    switch (dtype) {
        case BOZKURT_DTYPE_FP32:
            return dispatch_forward<float>(r, w, k, v, a, b, y, sa, s_ckpt,
                                           nullptr, nullptr, B, T, H, N, chunk_len, stream);
        case BOZKURT_DTYPE_FP16:
            return dispatch_forward<__half>(r, w, k, v, a, b, y, sa, s_ckpt,
                                            nullptr, nullptr, B, T, H, N, chunk_len, stream);
        case BOZKURT_DTYPE_BF16:
            return dispatch_forward<__nv_bfloat16>(r, w, k, v, a, b, y, sa, s_ckpt,
                                                  nullptr, nullptr, B, T, H, N, chunk_len, stream);
        default: return BOZKURT_ERR_UNSUPPORTED_DTYPE;
    }
}

bozkurt_status bozkurt_wkv7_forward_state(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b,
    void* y,
    const float* s_in, float* s_out,
    void* sa, void* s_ckpt,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype) {
    bozkurt_status st = validate_wkv7(
        B, T, H, N, chunk_len, dtype, s_ckpt != nullptr);
    if (st != BOZKURT_OK) return st;
    const void* const inputs[] = {r, w, k, v, a, b};
    if ((st = validate_inputs(inputs, 6)) != BOZKURT_OK) return st;
    if (y == nullptr) return BOZKURT_ERR_INVALID_ARG;
    const cudaStream_t stream = ctx != nullptr ? ctx->stream : nullptr;

    switch (dtype) {
        case BOZKURT_DTYPE_FP32:
            return dispatch_forward<float>(r, w, k, v, a, b, y, sa, s_ckpt, s_in, s_out,
                                           B, T, H, N, chunk_len, stream);
        case BOZKURT_DTYPE_FP16:
            return dispatch_forward<__half>(r, w, k, v, a, b, y, sa, s_ckpt, s_in, s_out,
                                            B, T, H, N, chunk_len, stream);
        case BOZKURT_DTYPE_BF16:
            return dispatch_forward<__nv_bfloat16>(r, w, k, v, a, b, y, sa, s_ckpt, s_in,
                                                  s_out, B, T, H, N, chunk_len, stream);
        default: return BOZKURT_ERR_UNSUPPORTED_DTYPE;
    }
}

bozkurt_status bozkurt_wkv7_backward(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b, const void* dy,
    const void* sa, const void* s_ckpt,
    void* dr, void* dw, void* dk, void* dv, void* da, void* db,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype) {
    bozkurt_status st = validate_wkv7(B, T, H, N, chunk_len, dtype, true);
    if (st != BOZKURT_OK) return st;
    const void* const inputs[] = {r, w, k, v, a, b, dy, sa, s_ckpt};
    if ((st = validate_inputs(inputs, 9)) != BOZKURT_OK) return st;
    const void* const outputs[] = {dr, dw, dk, dv, da, db};
    if ((st = validate_inputs(outputs, 6)) != BOZKURT_OK) return st;
    const cudaStream_t stream = ctx != nullptr ? ctx->stream : nullptr;

    switch (dtype) {
        case BOZKURT_DTYPE_FP32:
            return dispatch_backward<float>(r, w, k, v, a, b, dy, sa, s_ckpt, nullptr,
                                            nullptr, dr, dw, dk, dv, da, db, B, T, H, N,
                                            chunk_len, stream);
        case BOZKURT_DTYPE_FP16:
            return dispatch_backward<__half>(r, w, k, v, a, b, dy, sa, s_ckpt, nullptr,
                                             nullptr, dr, dw, dk, dv, da, db, B, T, H, N,
                                             chunk_len, stream);
        case BOZKURT_DTYPE_BF16:
            return dispatch_backward<__nv_bfloat16>(r, w, k, v, a, b, dy, sa, s_ckpt,
                                                   nullptr, nullptr, dr, dw, dk, dv, da,
                                                   db, B, T, H, N, chunk_len, stream);
        default: return BOZKURT_ERR_UNSUPPORTED_DTYPE;
    }
}

bozkurt_status bozkurt_wkv7_backward_state(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b, const void* dy,
    const void* sa, const void* s_ckpt,
    const float* ds_out, float* ds_in,
    void* dr, void* dw, void* dk, void* dv, void* da, void* db,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype) {
    bozkurt_status st = validate_wkv7(B, T, H, N, chunk_len, dtype, true);
    if (st != BOZKURT_OK) return st;
    const void* const inputs[] = {r, w, k, v, a, b, dy, sa, s_ckpt};
    if ((st = validate_inputs(inputs, 9)) != BOZKURT_OK) return st;
    const void* const outputs[] = {dr, dw, dk, dv, da, db};
    if ((st = validate_inputs(outputs, 6)) != BOZKURT_OK) return st;
    const cudaStream_t stream = ctx != nullptr ? ctx->stream : nullptr;

    switch (dtype) {
        case BOZKURT_DTYPE_FP32:
            return dispatch_backward<float>(r, w, k, v, a, b, dy, sa, s_ckpt, ds_out,
                                            ds_in, dr, dw, dk, dv, da, db, B, T, H, N,
                                            chunk_len, stream);
        case BOZKURT_DTYPE_FP16:
            return dispatch_backward<__half>(r, w, k, v, a, b, dy, sa, s_ckpt, ds_out,
                                             ds_in, dr, dw, dk, dv, da, db, B, T, H, N,
                                             chunk_len, stream);
        case BOZKURT_DTYPE_BF16:
            return dispatch_backward<__nv_bfloat16>(r, w, k, v, a, b, dy, sa, s_ckpt,
                                                   ds_out, ds_in, dr, dw, dk, dv, da, db,
                                                   B, T, H, N, chunk_len, stream);
        default: return BOZKURT_ERR_UNSUPPORTED_DTYPE;
    }
}

}  // extern "C"
