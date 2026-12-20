// Introspection, device/SM check and error helpers for the engine C ABI.
// Pure CUDA: no PyTorch headers.

#include <cuda_runtime.h>
#include <cstdio>

#include "bozkurt_cuda.h"

namespace {

const char* const kArchs = "80,86,89,90 (+PTX 90)";

}  // namespace

extern "C" {

const char* bozkurt_status_string(bozkurt_status status) {
    switch (status) {
        case BOZKURT_OK: return "ok";
        case BOZKURT_ERR_INVALID_ARG: return "invalid argument";
        case BOZKURT_ERR_UNSUPPORTED_DTYPE: return "unsupported dtype";
        case BOZKURT_ERR_UNSUPPORTED_ARCH: return "unsupported SM architecture (need SM80+)";
        case BOZKURT_ERR_CUDA: return "CUDA runtime error";
        case BOZKURT_ERR_NO_MEMORY: return "CUDA out of memory";
        case BOZKURT_ERR_NOT_INITIALIZED: return "CUDA not initialized (no driver/device)";
        default: return "unknown status";
    }
}

const char* bozkurt_dtype_name(bozkurt_dtype dtype) {
    switch (dtype) {
        case BOZKURT_DTYPE_FP32: return "fp32";
        case BOZKURT_DTYPE_FP16: return "fp16";
        case BOZKURT_DTYPE_BF16: return "bf16";
        default: return "unknown";
    }
}

size_t bozkurt_dtype_size(bozkurt_dtype dtype) {
    switch (dtype) {
        case BOZKURT_DTYPE_FP32: return 4;
        case BOZKURT_DTYPE_FP16: return 2;
        case BOZKURT_DTYPE_BF16: return 2;
        default: return 0;
    }
}

const char* bozkurt_compiled_archs(void) { return kArchs; }

bozkurt_status bozkurt_last_cuda_error(char* buf, size_t buf_size) {
    const cudaError_t err = cudaGetLastError();
    if (buf != nullptr && buf_size > 0) {
        const char* msg = cudaGetErrorString(err);
        std::snprintf(buf, buf_size, "%s", msg != nullptr ? msg : "unknown CUDA error");
    }
    return err == cudaSuccess ? BOZKURT_OK : BOZKURT_ERR_CUDA;
}

bozkurt_status bozkurt_check_device(
    int device_index,
    int* out_major,
    int* out_minor,
    char* out_name,
    size_t name_buf_size,
    int* out_driver_version,
    int* out_runtime_version) {
    if (device_index < 0) return BOZKURT_ERR_INVALID_ARG;

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver) {
        return BOZKURT_ERR_NOT_INITIALIZED;
    }
    if (err != cudaSuccess) return BOZKURT_ERR_CUDA;
    if (device_index >= count) return BOZKURT_ERR_INVALID_ARG;

    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, device_index);
    if (err != cudaSuccess) return BOZKURT_ERR_CUDA;

    if (out_major != nullptr) *out_major = prop.major;
    if (out_minor != nullptr) *out_minor = prop.minor;
    if (out_name != nullptr && name_buf_size > 0) {
        std::snprintf(out_name, name_buf_size, "%s", prop.name);
    }

    int driver = 0;
    int runtime = 0;
    if (cudaDriverGetVersion(&driver) != cudaSuccess) driver = 0;
    if (cudaRuntimeGetVersion(&runtime) != cudaSuccess) runtime = 0;
    if (out_driver_version != nullptr) *out_driver_version = driver;
    if (out_runtime_version != nullptr) *out_runtime_version = runtime;

    // SM80 is the oldest arch this engine targets. Newer SMs are accepted:
    // the build embeds SM90 PTX that the driver can JIT forward.
    if (prop.major < 8) return BOZKURT_ERR_UNSUPPORTED_ARCH;
    return BOZKURT_OK;
}

}  // extern "C"
