// PyTorch bindings for the fused RoPE CUDA kernels.
//
// The .cu file is pure CUDA; this file owns all tensor handling so that nvcc
// never has to parse PyTorch headers.

#include <torch/extension.h>

// Windows/Python headers pulled in by torch define `small` as `char`
// (rpcndr.h) and min/max macros; drop them before the CUDA headers.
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

#include "fused_rope.h"

namespace {

inline int dtype_tag(const torch::Tensor& t) {
    if (t.scalar_type() == torch::kFloat) return kRopeDtypeFloat;
    if (t.scalar_type() == torch::kBFloat16) return kRopeDtypeBFloat16;
    TORCH_CHECK(false, "unsupported dtype ", t.scalar_type(), " (expected fp32 or bf16)");
}

struct Common {
    int rows;
    int seq;
    int dim;
    int tag;
};

inline Common check_inputs(const torch::Tensor& x, const torch::Tensor& cos,
                           const torch::Tensor& sin) {
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(cos.is_cuda() && sin.is_cuda(), "cos/sin must be on CUDA");
    TORCH_CHECK(cos.is_contiguous() && sin.is_contiguous(), "cos/sin must be contiguous");
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dims");
    TORCH_CHECK(cos.sizes() == sin.sizes(), "cos/sin shapes must match");
    TORCH_CHECK(cos.scalar_type() == x.scalar_type(), "cos dtype must match x");
    TORCH_CHECK(cos.size(-1) == x.size(-1), "cos last dim must match x");
    TORCH_CHECK(cos.size(-2) == x.size(-2), "cos seq dim must match x");
    const int dim = (int)x.size(-1);
    TORCH_CHECK(dim % 2 == 0, "rope dim must be even");
    const long long rows = x.numel() / dim;
    TORCH_CHECK(rows <= INT_MAX, "too many rows");
    return Common{(int)rows, (int)x.size(-2), dim, dtype_tag(x)};
}

}  // namespace

torch::Tensor fused_rope_forward(torch::Tensor x, torch::Tensor cos, torch::Tensor sin) {
    const Common c = check_inputs(x, cos, sin);
    const c10::cuda::CUDAGuard device_guard(x.device());
    auto y = torch::empty_like(x);
    fused_rope_forward_launch(x.data_ptr(), cos.data_ptr(), sin.data_ptr(), y.data_ptr(),
                             c.rows, c.seq, c.dim, c.tag,
                             c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor fused_rope_backward(torch::Tensor dy, torch::Tensor cos, torch::Tensor sin) {
    const Common c = check_inputs(dy, cos, sin);
    const c10::cuda::CUDAGuard device_guard(dy.device());
    auto dx = torch::empty_like(dy);
    fused_rope_backward_launch(dy.data_ptr(), cos.data_ptr(), sin.data_ptr(), dx.data_ptr(),
                              c.rows, c.seq, c.dim, c.tag,
                              c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Fused RoPE forward/backward (CUDA)";
    m.def("forward", &fused_rope_forward, "Fused RoPE forward",
          pybind11::arg("x"), pybind11::arg("cos"), pybind11::arg("sin"));
    m.def("backward", &fused_rope_backward, "Fused RoPE backward",
          pybind11::arg("dy"), pybind11::arg("cos"), pybind11::arg("sin"));
}
