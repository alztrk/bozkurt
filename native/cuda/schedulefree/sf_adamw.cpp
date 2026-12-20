// PyTorch bindings for the fused Schedule-Free AdamW kernel.
//
// The .cu file is pure CUDA; this file owns all tensor handling so that nvcc
// never has to parse PyTorch headers.

#include <torch/extension.h>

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

#include "sf_adamw.h"

namespace {

inline void check_float_cuda(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be on CUDA");
    TORCH_CHECK(t.scalar_type() == torch::kFloat, name, " must be fp32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

}  // namespace

void sf_adamw_step(torch::Tensor p, torch::Tensor grad, torch::Tensor z,
                   torch::Tensor v, double ckp1, double lr, double beta1,
                   double beta2, double bias_correction2, double weight_decay,
                   double eps) {
    check_float_cuda(p, "p");
    check_float_cuda(grad, "grad");
    check_float_cuda(z, "z");
    check_float_cuda(v, "v");
    TORCH_CHECK(grad.sizes() == p.sizes(), "grad shape must match p");
    TORCH_CHECK(z.sizes() == p.sizes(), "z shape must match p");
    TORCH_CHECK(v.sizes() == p.sizes(), "v shape must match p");

    const c10::cuda::CUDAGuard device_guard(p.device());
    // Python yolundaki `lr * (beta1 * (1 - ckp1) - 1)` ifadesi float64'te
    // hesaplanip float32'ye donusturulur; ayni sirayi koruyoruz.
    const float alpha = (float)(lr * (beta1 * (1.0 - ckp1) - 1.0));
    const float one_minus_beta2 = (float)(1.0 - beta2);
    const float inv_bias_correction2 = (float)(1.0 / bias_correction2);
    sf_adamw_launch(p.data_ptr<float>(), grad.data_ptr<float>(),
                    z.data_ptr<float>(), v.data_ptr<float>(), p.numel(),
                    (float)ckp1, (float)lr, (float)beta2, one_minus_beta2,
                    inv_bias_correction2, (float)weight_decay, (float)eps,
                    alpha, c10::cuda::getCurrentCUDAStream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Fused Schedule-Free AdamW step (CUDA)";
    m.def("step", &sf_adamw_step, "Fused Schedule-Free AdamW update",
          pybind11::arg("p"), pybind11::arg("grad"), pybind11::arg("z"),
          pybind11::arg("v"), pybind11::arg("ckp1"), pybind11::arg("lr"),
          pybind11::arg("beta1"), pybind11::arg("beta2"),
          pybind11::arg("bias_correction2"), pybind11::arg("weight_decay"),
          pybind11::arg("eps"));
}
