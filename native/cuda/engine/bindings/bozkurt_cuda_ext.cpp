// PyTorch bindings for the Bozkurt CUDA engine.
//
// The .cu files are pure CUDA; all PyTorch/Python headers live here so nvcc
// never parses them. Mirrors the build habits of native/cuda/fused_rmsnorm.

#include <torch/extension.h>

// Windows/Python headers pulled in by torch define `small` as `char`
// (rpcndr.h), which corrupts identifiers in torch's CUDA headers, and
// windows.h defines min/max macros. Drop them before the CUDA headers.
#ifdef small
#undef small
#endif
#ifdef min
#undef min
#endif
#ifdef max
#undef max
#endif

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "bozkurt_cuda.h"

namespace {

inline bozkurt_dtype to_bozkurt_dtype(const c10::ScalarType type) {
    switch (type) {
        case torch::kFloat32: return BOZKURT_DTYPE_FP32;
        case torch::kFloat16: return BOZKURT_DTYPE_FP16;
        case torch::kBFloat16: return BOZKURT_DTYPE_BF16;
        default:
            TORCH_CHECK(false, "unsupported dtype ", type, " (expected fp32, fp16 or bf16)");
    }
}

inline void check_tensor(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be on CUDA");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

inline bozkurt_ctx make_ctx() {
    bozkurt_ctx ctx{};
    ctx.stream = c10::cuda::getCurrentCUDAStream();
    ctx.workspace = nullptr;
    ctx.workspace_size = 0;
    return ctx;
}

inline void check_status(bozkurt_status status, const char* what) {
    if (status != BOZKURT_OK) {
        char cuda_msg[256] = {0};
        bozkurt_last_cuda_error(cuda_msg, sizeof(cuda_msg));
        TORCH_CHECK(false, what, " failed: ", bozkurt_status_string(status),
                    (cuda_msg[0] != '\0' ? " (" : ""), cuda_msg,
                    (cuda_msg[0] != '\0' ? ")" : ""));
    }
}

}  // namespace

torch::Tensor swiglu_forward(torch::Tensor gate, torch::Tensor up) {
    check_tensor(gate, "gate");
    check_tensor(up, "up");
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must have the same shape");
    TORCH_CHECK(gate.scalar_type() == up.scalar_type(), "gate and up must have the same dtype");
    TORCH_CHECK(gate.dim() >= 1, "gate must have at least one dim");

    const int64_t n = gate.size(-1);
    TORCH_CHECK(n > 0, "last dim must be non-empty");
    const int64_t rows = gate.numel() / n;

    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto out = torch::empty_like(gate);
    bozkurt_ctx ctx = make_ctx();

    const bozkurt_status status = bozkurt_swiglu_forward(
        &ctx, gate.data_ptr(), up.data_ptr(), out.data_ptr(), rows, n,
        to_bozkurt_dtype(gate.scalar_type()));
    check_status(status, "bozkurt_swiglu_forward");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> swiglu_backward(
    torch::Tensor dout, torch::Tensor gate, torch::Tensor up) {
    check_tensor(dout, "dout");
    check_tensor(gate, "gate");
    check_tensor(up, "up");
    TORCH_CHECK(dout.sizes() == gate.sizes(), "dout and gate must have the same shape");
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must have the same shape");
    TORCH_CHECK(dout.scalar_type() == gate.scalar_type(), "dout and gate must have the same dtype");
    TORCH_CHECK(gate.scalar_type() == up.scalar_type(), "gate and up must have the same dtype");
    TORCH_CHECK(gate.dim() >= 1, "gate must have at least one dim");

    const int64_t n = gate.size(-1);
    TORCH_CHECK(n > 0, "last dim must be non-empty");
    const int64_t rows = gate.numel() / n;

    const c10::cuda::CUDAGuard device_guard(gate.device());
    auto dgate = torch::empty_like(gate);
    auto dup = torch::empty_like(up);
    bozkurt_ctx ctx = make_ctx();

    const bozkurt_status status = bozkurt_swiglu_backward(
        &ctx, dout.data_ptr(), gate.data_ptr(), up.data_ptr(), dgate.data_ptr(),
        dup.data_ptr(), rows, n, to_bozkurt_dtype(gate.scalar_type()));
    check_status(status, "bozkurt_swiglu_backward");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dgate, dup};
}

pybind11::dict check_device(int device_index) {
    int major = -1;
    int minor = -1;
    int driver = -1;
    int runtime = -1;
    char name[256] = {0};

    const bozkurt_status status = bozkurt_check_device(
        device_index, &major, &minor, name, sizeof(name), &driver, &runtime);

    pybind11::dict out;
    out["status"] = static_cast<int>(status);
    out["status_string"] = bozkurt_status_string(status);
    out["ok"] = status == BOZKURT_OK;
    out["device_index"] = device_index;
    out["name"] = name;
    out["sm_major"] = major;
    out["sm_minor"] = minor;
    out["driver_version"] = driver;
    out["runtime_version"] = runtime;
    out["compiled_archs"] = bozkurt_compiled_archs();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Bozkurt CUDA engine: fused SwiGLU + workspace/device helpers";

    m.def("swiglu_forward", &swiglu_forward, "out = silu(gate) * up",
          pybind11::arg("gate"), pybind11::arg("up"));
    m.def("swiglu_backward", &swiglu_backward,
          "dgate, dup = backward(dout, gate, up)",
          pybind11::arg("dout"), pybind11::arg("gate"), pybind11::arg("up"));
    m.def("check_device", &check_device, "Query SM version / driver for a device",
          pybind11::arg("device_index") = 0);
    m.def("compiled_archs", &bozkurt_compiled_archs, "SM versions embedded in this build");
}
