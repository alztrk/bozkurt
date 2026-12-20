// PyTorch bindings for the fused residual + RMSNorm CUDA kernels.
//
// The .cu file is pure CUDA; this file owns all tensor handling so that nvcc
// never has to parse PyTorch headers.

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

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#include "fused_rmsnorm.h"

namespace {

inline int dtype_tag(const torch::Tensor& t) {
    if (t.scalar_type() == torch::kFloat) return kDtypeFloat;
    if (t.scalar_type() == torch::kBFloat16) return kDtypeBFloat16;
    TORCH_CHECK(false, "unsupported dtype ", t.scalar_type(), " (expected fp32 or bf16)");
}

inline void check_common(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be on CUDA");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

}  // namespace

std::vector<torch::Tensor> fused_rmsnorm_forward(
    torch::Tensor x,
    c10::optional<torch::Tensor> residual,
    torch::Tensor weight,
    double eps) {
    check_common(x, "x");
    check_common(weight, "weight");
    TORCH_CHECK(x.dim() >= 1, "x must have at least one dim");
    TORCH_CHECK(weight.dim() == 1, "weight must be 1-D");
    TORCH_CHECK(weight.size(0) == x.size(-1), "weight size must match x.size(-1)");

    const c10::cuda::CUDAGuard device_guard(x.device());
    const int N = (int)x.size(-1);
    const long long rows = x.numel() / N;
    TORCH_CHECK(rows <= INT_MAX, "too many rows");
    TORCH_CHECK(N + 256 <= 12288, "N too large for this kernel (shared memory)");

    torch::Tensor res;
    const void* res_ptr = nullptr;
    if (residual.has_value() && residual->defined()) {
        res = residual->contiguous();
        TORCH_CHECK(res.is_cuda(), "residual must be on CUDA");
        TORCH_CHECK(res.sizes() == x.sizes(), "residual shape must match x");
        TORCH_CHECK(res.scalar_type() == x.scalar_type(), "residual dtype must match x");
        res_ptr = res.data_ptr();
    }

    auto y = torch::empty_like(x);
    auto rr = torch::empty({rows, (long long)N}, x.options().dtype(torch::kFloat32));
    auto rstd = torch::empty({rows}, x.options().dtype(torch::kFloat32));

    fused_residual_rmsnorm_forward_launch(
        x.data_ptr(), res_ptr, weight.data_ptr(), y.data_ptr(),
        rr.data_ptr<float>(), rstd.data_ptr<float>(),
        (int)rows, N, (float)eps, dtype_tag(x),
        c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {y, rr, rstd};
}

std::vector<torch::Tensor> fused_rmsnorm_backward(
    torch::Tensor dy,
    torch::Tensor rr,
    torch::Tensor weight,
    torch::Tensor rstd) {
    check_common(dy, "dy");
    check_common(rr, "rr");
    check_common(weight, "weight");
    check_common(rstd, "rstd");

    const c10::cuda::CUDAGuard device_guard(dy.device());
    const int N = (int)dy.size(-1);
    const long long rows = dy.numel() / N;
    TORCH_CHECK(rows <= INT_MAX, "too many rows");
    TORCH_CHECK(N + 256 <= 12288, "N too large for this kernel (shared memory)");
    TORCH_CHECK(rr.scalar_type() == torch::kFloat32, "rr must be fp32");
    TORCH_CHECK(rstd.scalar_type() == torch::kFloat32, "rstd must be fp32");

    auto dx = torch::empty_like(dy);
    auto dw = torch::zeros({(long long)N}, dy.options().dtype(torch::kFloat32));

    fused_rmsnorm_backward_launch(
        dy.data_ptr(), rr.data_ptr<float>(), weight.data_ptr(),
        rstd.data_ptr<float>(), dx.data_ptr(), dw.data_ptr<float>(),
        (int)rows, N, dtype_tag(dy),
        c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {dx, dw};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Fused residual-add + RMSNorm forward/backward (CUDA)";

    m.def("forward", &fused_rmsnorm_forward,
          "Fused residual + RMSNorm forward",
          pybind11::arg("x"),
          pybind11::arg("residual"),
          pybind11::arg("weight"),
          pybind11::arg("eps"));

    m.def("backward", &fused_rmsnorm_backward,
          "Fused residual + RMSNorm backward",
          pybind11::arg("dy"),
          pybind11::arg("rr"),
          pybind11::arg("weight"),
          pybind11::arg("rstd"));
}
