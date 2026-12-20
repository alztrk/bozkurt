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

#ifdef __cplusplus
}  // extern "C"
#endif
