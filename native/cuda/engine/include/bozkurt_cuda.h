// bozkurt_cuda.h -- single C ABI shared by the CUDA kernels, the PyTorch
// binding and the Rust FFI crate.
//
// Rules for this header:
//   * pure C, only <cuda_runtime.h> + the C standard library,
//   * no PyTorch / Python / C++ headers,
//   * every entry point returns a bozkurt_status (except the free helpers),
//   * stream + workspace are passed explicitly, nothing is hidden in globals.
#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(BOZKURT_CUDA_BUILD_SHARED)
#define BOZKURT_CUDA_API __declspec(dllexport)
#elif defined(_WIN32) && defined(BOZKURT_CUDA_USE_SHARED)
#define BOZKURT_CUDA_API __declspec(dllimport)
#else
#define BOZKURT_CUDA_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------
// dtypes
// ---------------------------------------------------------------------------
typedef enum bozkurt_dtype {
    BOZKURT_DTYPE_FP32 = 0,
    BOZKURT_DTYPE_FP16 = 1,
    BOZKURT_DTYPE_BF16 = 2,
} bozkurt_dtype;

// ---------------------------------------------------------------------------
// status codes
// ---------------------------------------------------------------------------
typedef enum bozkurt_status {
    BOZKURT_OK = 0,
    BOZKURT_ERR_INVALID_ARG = 1,
    BOZKURT_ERR_UNSUPPORTED_DTYPE = 2,
    BOZKURT_ERR_UNSUPPORTED_ARCH = 3,
    BOZKURT_ERR_CUDA = 4,
    BOZKURT_ERR_NO_MEMORY = 5,
    BOZKURT_ERR_NOT_INITIALIZED = 6,
} bozkurt_status;

// Per-call context: fixed stream + optional reusable workspace.
// `stream` may be NULL (legacy default stream). `workspace` may be NULL when
// the kernel does not need scratch memory (SwiGLU does not).
typedef struct bozkurt_ctx {
    cudaStream_t stream;
    void* workspace;
    size_t workspace_size;
} bozkurt_ctx;

// Reusable, grow-only GPU buffer. One allocation per size class, never per
// call. Not thread safe: one workspace belongs to one host thread/stream.
// Treat the fields as read-only; use the functions below.
typedef struct bozkurt_workspace {
    void* ptr;
    size_t capacity;
    cudaStream_t stream;
    int device;
    int reserved;
} bozkurt_workspace;

// ---------------------------------------------------------------------------
// introspection
// ---------------------------------------------------------------------------
BOZKURT_CUDA_API const char* bozkurt_status_string(bozkurt_status status);
BOZKURT_CUDA_API const char* bozkurt_dtype_name(bozkurt_dtype dtype);
BOZKURT_CUDA_API size_t bozkurt_dtype_size(bozkurt_dtype dtype);

// SM versions this build contains code for, e.g. "80,86,89,90 (+PTX 90)".
BOZKURT_CUDA_API const char* bozkurt_compiled_archs(void);

// Last CUDA error, copied into `buf` (always NUL terminated when buf_size > 0).
BOZKURT_CUDA_API bozkurt_status bozkurt_last_cuda_error(char* buf, size_t buf_size);

// ---------------------------------------------------------------------------
// device / architecture check
// ---------------------------------------------------------------------------
// Queries cudaGetDeviceProperties() for `device_index` and reports the SM
// version. Returns BOZKURT_ERR_UNSUPPORTED_ARCH when the device is older than
// SM80, BOZKURT_ERR_NOT_INITIALIZED when no driver/device is available.
// All out pointers are optional (pass NULL to ignore).
BOZKURT_CUDA_API bozkurt_status bozkurt_check_device(
    int device_index,
    int* out_major,
    int* out_minor,
    char* out_name,
    size_t name_buf_size,
    int* out_driver_version,
    int* out_runtime_version);

// ---------------------------------------------------------------------------
// workspace manager
// ---------------------------------------------------------------------------
// Zero-initialises the handle for `device` and remembers `stream`.
BOZKURT_CUDA_API bozkurt_status bozkurt_workspace_init(
    bozkurt_workspace* ws, int device, cudaStream_t stream);

// Switch the stream later calls are associated with (no reallocation).
BOZKURT_CUDA_API bozkurt_status bozkurt_workspace_set_stream(
    bozkurt_workspace* ws, cudaStream_t stream);

// Returns a buffer of at least `bytes`, growing the single backing allocation
// only when needed. `*out_ptr` is NULL when `bytes == 0`.
// Growing synchronises the workspace stream before freeing the old buffer.
BOZKURT_CUDA_API bozkurt_status bozkurt_workspace_reserve(
    bozkurt_workspace* ws, size_t bytes, void** out_ptr);

// Frees the buffer but keeps device/stream configuration.
BOZKURT_CUDA_API void bozkurt_workspace_reset(bozkurt_workspace* ws);

// Frees the buffer and clears the handle.
BOZKURT_CUDA_API void bozkurt_workspace_free(bozkurt_workspace* ws);

// ---------------------------------------------------------------------------
// fused SwiGLU:  out = silu(gate) * up,  silu(x) = x * sigmoid(x)
// ---------------------------------------------------------------------------
// gate/up/out are row-major [rows, n] contiguous buffers of `dtype`.
// FP32 accumulation regardless of storage dtype.
BOZKURT_CUDA_API bozkurt_status bozkurt_swiglu_forward(
    const bozkurt_ctx* ctx,
    const void* gate,
    const void* up,
    void* out,
    int64_t rows,
    int64_t n,
    bozkurt_dtype dtype);

// Backward:
//   dgate = dout * up * s * (1 + gate * (1 - s))
//   dup   = dout * gate * s            with s = sigmoid(gate)
BOZKURT_CUDA_API bozkurt_status bozkurt_swiglu_backward(
    const bozkurt_ctx* ctx,
    const void* dout,
    const void* gate,
    const void* up,
    void* dgate,
    void* dup,
    int64_t rows,
    int64_t n,
    bozkurt_dtype dtype);

// ---------------------------------------------------------------------------
// WKV-7: the RWKV-7 time-mix recurrence (forward, backward, state carrying)
// ---------------------------------------------------------------------------
// Per (batch, head) the state S is an N x N fp32 matrix and, for token t,
// with w_t = exp(W_SCALE * sigmoid(w_raw_t)), W_SCALE = -exp(-0.5):
//
//     S_t = S_{t-1} * diag(w_t) + (S_{t-1} a_t) b_t^T + k_t v_t^T
//     y_t = S_t r_t
//
// so w_t is in [exp(W_SCALE), 1] = [0.545, 1] and backward can invert it
// safely (1/w <= 1.84).
//
// Buffer layout (all pointers are device pointers, all buffers contiguous):
//
//   r,w,k,v,a,b, y, dy, dr,dw,dk,dv,da,db : [B,T,H,N], `dtype`
//   sa        : [B,T,H,N] fp32, forward output (S_{t-1} a_t), backward input
//   s_ckpt    : [B,H,T/chunk_len,N,N] fp32, state after each chunk
//   s_in/s_out: [B,H,N,N] fp32, state entering / leaving the sequence
//   ds_in/ds_out: [B,H,N,N] fp32, dL/dS entering / leaving the sequence
//
// Every fp32 state buffer is row-major S: element (i,j) lives at i*N+j.
// s_ckpt for (b,h,chunk c) starts at ((b*H+h)*(T/chunk_len)+c)*N*N and holds
// S after token (c+1)*chunk_len-1. H = C/N, N in {64,128} (64 is the
// validated size; 128 compiles but has not been tuned).
//
// All launches go to ctx->stream (NULL means the legacy default stream) and
// never synchronise; the caller orders work on the stream.

// Forward without state: starts from S=0. `s_ckpt` and `sa` may be NULL when
// the result is only used for inference; backward needs both.
BOZKURT_CUDA_API bozkurt_status bozkurt_wkv7_forward(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b,
    void* y, void* sa, void* s_ckpt,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype);

// Backward. `sa` and `s_ckpt` must come from the matching forward call and
// T % chunk_len must be 0. Gradients are written in full (not accumulated).
BOZKURT_CUDA_API bozkurt_status bozkurt_wkv7_backward(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b, const void* dy,
    const void* sa, const void* s_ckpt,
    void* dr, void* dw, void* dk, void* dv, void* da, void* db,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype);

// State-carrying forward (inference / segment training). `s_in == NULL`
// starts from zero, `s_out == NULL` discards the final state, `sa`/`s_ckpt`
// may be NULL. When `s_ckpt` is given, T % chunk_len must be 0.
BOZKURT_CUDA_API bozkurt_status bozkurt_wkv7_forward_state(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b,
    void* y,
    const float* s_in, float* s_out,
    void* sa, void* s_ckpt,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype);

// State-carrying backward: like bozkurt_wkv7_backward plus `ds_out` (gradient
// of the loss w.r.t. the final state, may be NULL) and `ds_in` (gradient
// w.r.t. the initial state, may be NULL; it is overwritten, so a caller
// chaining segments adds the results itself).
BOZKURT_CUDA_API bozkurt_status bozkurt_wkv7_backward_state(
    const bozkurt_ctx* ctx,
    const void* r, const void* w, const void* k, const void* v,
    const void* a, const void* b, const void* dy,
    const void* sa, const void* s_ckpt,
    const float* ds_out, float* ds_in,
    void* dr, void* dw, void* dk, void* dv, void* da, void* db,
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype);

// Host-only dimension/dtype validation shared by the four entry points above
// (never touches the GPU). Returns BOZKURT_OK, BOZKURT_ERR_INVALID_ARG or
// BOZKURT_ERR_UNSUPPORTED_DTYPE.
BOZKURT_CUDA_API bozkurt_status bozkurt_wkv7_check_dims(
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    bozkurt_dtype dtype);

// Host-only size helpers (0 when the arguments are invalid or overflow).
//   state_bytes      : B*H*N*N*4          (s_in, s_out, ds_in, ds_out)
//   checkpoint_bytes : B*H*(T/chunk_len)*N*N*4  (s_ckpt; needs T % chunk == 0)
BOZKURT_CUDA_API size_t bozkurt_wkv7_state_bytes(int64_t B, int64_t H, int64_t N);
BOZKURT_CUDA_API size_t bozkurt_wkv7_checkpoint_bytes(
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len);
// Scratch bytes the kernels need beyond the caller-provided activations.
// v1 needs none (0); reserved for future preload / state-merge variants.
BOZKURT_CUDA_API size_t bozkurt_wkv7_workspace_bytes(
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len);

#ifdef __cplusplus
}  // extern "C"
#endif
