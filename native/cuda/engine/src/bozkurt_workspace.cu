// Reusable GPU workspace: one grow-only buffer per handle, no allocation on
// the hot path. Pure CUDA: no PyTorch headers.

#include <cuda_runtime.h>
#include <cstdint>

#include "bozkurt_cuda.h"

namespace {

constexpr size_t kGranularity = size_t{1} << 20;  // 1 MiB

inline size_t round_up_granularity(size_t bytes) {
    return (bytes + kGranularity - 1) & ~(kGranularity - 1);
}

inline bozkurt_status from_cuda(cudaError_t err) {
    if (err == cudaSuccess) return BOZKURT_OK;
    if (err == cudaErrorMemoryAllocation) return BOZKURT_ERR_NO_MEMORY;
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        return BOZKURT_ERR_NOT_INITIALIZED;
    }
    return BOZKURT_ERR_CUDA;
}

// RAII-ish device guard: restores the previous device on scope exit.
struct DeviceGuard {
    int previous = -1;
    bool active = false;

    explicit DeviceGuard(int device) {
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        if (previous != device) {
            if (cudaSetDevice(device) != cudaSuccess) return;
        }
        active = true;
    }

    ~DeviceGuard() {
        if (active && previous >= 0) {
            // Best effort: restore the device that was current before.
            int current = -1;
            if (cudaGetDevice(&current) == cudaSuccess && current != previous) {
                cudaSetDevice(previous);
            }
        }
    }
};

}  // namespace

extern "C" {

bozkurt_status bozkurt_workspace_init(bozkurt_workspace* ws, int device, cudaStream_t stream) {
    if (ws == nullptr) return BOZKURT_ERR_INVALID_ARG;
    ws->ptr = nullptr;
    ws->capacity = 0;
    ws->stream = stream;
    ws->device = device;
    ws->reserved = 0;

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        return BOZKURT_ERR_NOT_INITIALIZED;
    }
    if (err != cudaSuccess) return BOZKURT_ERR_CUDA;
    if (device < 0 || device >= count) return BOZKURT_ERR_INVALID_ARG;
    return BOZKURT_OK;
}

bozkurt_status bozkurt_workspace_set_stream(bozkurt_workspace* ws, cudaStream_t stream) {
    if (ws == nullptr) return BOZKURT_ERR_INVALID_ARG;
    ws->stream = stream;
    return BOZKURT_OK;
}

bozkurt_status bozkurt_workspace_reserve(bozkurt_workspace* ws, size_t bytes, void** out_ptr) {
    if (ws == nullptr || out_ptr == nullptr) return BOZKURT_ERR_INVALID_ARG;
    if (bytes == 0) {
        *out_ptr = nullptr;
        return BOZKURT_OK;
    }
    if (ws->ptr != nullptr && bytes <= ws->capacity) {
        *out_ptr = ws->ptr;
        return BOZKURT_OK;
    }
    if (bytes > SIZE_MAX - kGranularity) return BOZKURT_ERR_INVALID_ARG;

    // Grow geometrically (amortised O(1)) but never below the 1 MiB rounding.
    size_t want = round_up_granularity(bytes);
    if (ws->capacity > 0 && ws->capacity <= SIZE_MAX / 2) {
        const size_t doubled = ws->capacity * 2;
        if (doubled > want && doubled <= SIZE_MAX - kGranularity) {
            want = round_up_granularity(doubled);
        }
    }

    DeviceGuard guard(ws->device);
    if (!guard.active) return BOZKURT_ERR_CUDA;

    // The old buffer may still be in use by queued kernels on this stream.
    if (ws->ptr != nullptr) {
        cudaError_t sync = ws->stream != nullptr ? cudaStreamSynchronize(ws->stream)
                                                : cudaDeviceSynchronize();
        if (sync != cudaSuccess) return from_cuda(sync);
        cudaError_t freed = cudaFree(ws->ptr);
        if (freed != cudaSuccess) return from_cuda(freed);
        ws->ptr = nullptr;
        ws->capacity = 0;
    }

    void* fresh = nullptr;
    const cudaError_t err = cudaMalloc(&fresh, want);
    if (err != cudaSuccess) return from_cuda(err);

    ws->ptr = fresh;
    ws->capacity = want;
    *out_ptr = fresh;
    return BOZKURT_OK;
}

void bozkurt_workspace_reset(bozkurt_workspace* ws) {
    if (ws == nullptr || ws->ptr == nullptr) return;
    DeviceGuard guard(ws->device);
    if (guard.active) {
        cudaFree(ws->ptr);
    }
    ws->ptr = nullptr;
    ws->capacity = 0;
}

void bozkurt_workspace_free(bozkurt_workspace* ws) {
    if (ws == nullptr) return;
    bozkurt_workspace_reset(ws);
    ws->stream = nullptr;
    ws->device = -1;
    ws->reserved = 0;
}

}  // extern "C"
