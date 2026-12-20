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

// ---------------------------------------------------------------------------
// WKV-7 (RWKV-7 time-mix)
// ---------------------------------------------------------------------------
namespace {

inline void check_wkv7_inputs(
    const std::vector<torch::Tensor>& ts,
    int64_t B, int64_t T, int64_t H, int64_t N, torch::ScalarType dtype) {
    for (const auto& t : ts) {
        check_tensor(t, "wkv7 input");
        TORCH_CHECK(t.dim() == 4 && t.size(0) == B && t.size(1) == T && t.size(2) == H &&
                        t.size(3) == N,
                    "wkv7 inputs must all be [B,T,H,N]");
        TORCH_CHECK(t.scalar_type() == dtype, "wkv7 inputs must share one dtype");
    }
}

inline void check_wkv7_fp32(
    const torch::Tensor& t, int64_t B, int64_t T, int64_t H, int64_t N, const char* name) {
    check_tensor(t, name);
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be fp32");
    TORCH_CHECK(t.dim() == 4 && t.size(0) == B && t.size(1) == T && t.size(2) == H &&
                    t.size(3) == N,
                name, " must be [B,T,H,N]");
}

inline void check_wkv7_state(
    const torch::Tensor& t, int64_t B, int64_t H, int64_t N, const char* name) {
    check_tensor(t, name);
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be fp32");
    TORCH_CHECK(t.dim() == 4 && t.size(0) == B && t.size(1) == H && t.size(2) == N &&
                    t.size(3) == N,
                name, " must be [B,H,N,N]");
}

inline void check_wkv7_chunk(int64_t T, int64_t chunk_len) {
    TORCH_CHECK(chunk_len > 0 && T % chunk_len == 0, "chunk_len must divide T");
}

}  // namespace

std::vector<torch::Tensor> wkv7_forward(
    torch::Tensor r, torch::Tensor w, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b, int64_t chunk_len) {
    TORCH_CHECK(r.dim() == 4, "r must be [B,T,H,N]");
    const int64_t B = r.size(0), T = r.size(1), H = r.size(2), N = r.size(3);
    check_wkv7_inputs({r, w, k, v, a, b}, B, T, H, N, r.scalar_type());
    check_wkv7_chunk(T, chunk_len);

    const c10::cuda::CUDAGuard device_guard(r.device());
    auto y = torch::empty_like(r);
    auto sa = torch::empty({B, T, H, N}, r.options().dtype(torch::kFloat32));
    auto s_ckpt = torch::empty({B, H, T / chunk_len, N, N}, r.options().dtype(torch::kFloat32));
    bozkurt_ctx ctx = make_ctx();

    const bozkurt_status status = bozkurt_wkv7_forward(
        &ctx, r.data_ptr(), w.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(),
        b.data_ptr(), y.data_ptr(), sa.data_ptr(), s_ckpt.data_ptr(), B, T, H, N,
        chunk_len, to_bozkurt_dtype(r.scalar_type()));
    check_status(status, "bozkurt_wkv7_forward");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, sa, s_ckpt};
}

std::vector<torch::Tensor> wkv7_backward(
    torch::Tensor dy, torch::Tensor r, torch::Tensor w, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b, torch::Tensor sa, torch::Tensor s_ckpt,
    int64_t chunk_len) {
    TORCH_CHECK(r.dim() == 4, "r must be [B,T,H,N]");
    const int64_t B = r.size(0), T = r.size(1), H = r.size(2), N = r.size(3);
    check_wkv7_inputs({r, w, k, v, a, b}, B, T, H, N, r.scalar_type());
    check_wkv7_inputs({dy}, B, T, H, N, r.scalar_type());
    check_wkv7_fp32(sa, B, T, H, N, "sa");
    check_wkv7_chunk(T, chunk_len);
    check_wkv7_state(s_ckpt, B, H, N, "s_ckpt");
    TORCH_CHECK(s_ckpt.size(2) == T / chunk_len, "s_ckpt must be [B,H,T/chunk,N,N]");

    const c10::cuda::CUDAGuard device_guard(r.device());
    auto dr = torch::empty_like(r);
    auto dw = torch::empty_like(r);
    auto dk = torch::empty_like(r);
    auto dv = torch::empty_like(r);
    auto da = torch::empty_like(r);
    auto db = torch::empty_like(r);
    bozkurt_ctx ctx = make_ctx();

    const bozkurt_status status = bozkurt_wkv7_backward(
        &ctx, r.data_ptr(), w.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(),
        b.data_ptr(), dy.data_ptr(), sa.data_ptr(), s_ckpt.data_ptr(),
        dr.data_ptr(), dw.data_ptr(), dk.data_ptr(), dv.data_ptr(), da.data_ptr(),
        db.data_ptr(), B, T, H, N, chunk_len, to_bozkurt_dtype(r.scalar_type()));
    check_status(status, "bozkurt_wkv7_backward");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dr, dw, dk, dv, da, db};
}

std::vector<torch::Tensor> wkv7_forward_state(
    torch::Tensor r, torch::Tensor w, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b, const c10::optional<torch::Tensor>& s_in,
    int64_t chunk_len) {
    TORCH_CHECK(r.dim() == 4, "r must be [B,T,H,N]");
    const int64_t B = r.size(0), T = r.size(1), H = r.size(2), N = r.size(3);
    check_wkv7_inputs({r, w, k, v, a, b}, B, T, H, N, r.scalar_type());
    TORCH_CHECK(chunk_len > 0, "chunk_len must be positive");
    if (s_in.has_value()) check_wkv7_state(*s_in, B, H, N, "s_in");

    const c10::cuda::CUDAGuard device_guard(r.device());
    auto y = torch::empty_like(r);
    auto s_out = torch::empty({B, H, N, N}, r.options().dtype(torch::kFloat32));
    bozkurt_ctx ctx = make_ctx();

    const float* s_in_ptr = s_in.has_value() ? s_in->data_ptr<float>() : nullptr;
    const bozkurt_status status = bozkurt_wkv7_forward_state(
        &ctx, r.data_ptr(), w.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(),
        b.data_ptr(), y.data_ptr(), s_in_ptr, s_out.data_ptr<float>(), nullptr, nullptr,
        B, T, H, N, chunk_len, to_bozkurt_dtype(r.scalar_type()));
    check_status(status, "bozkurt_wkv7_forward_state");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, s_out};
}

std::vector<torch::Tensor> wkv7_backward_state(
    torch::Tensor dy, torch::Tensor r, torch::Tensor w, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b, torch::Tensor sa, torch::Tensor s_ckpt,
    const c10::optional<torch::Tensor>& ds_out, int64_t chunk_len) {
    TORCH_CHECK(r.dim() == 4, "r must be [B,T,H,N]");
    const int64_t B = r.size(0), T = r.size(1), H = r.size(2), N = r.size(3);
    check_wkv7_inputs({r, w, k, v, a, b}, B, T, H, N, r.scalar_type());
    check_wkv7_inputs({dy}, B, T, H, N, r.scalar_type());
    check_wkv7_fp32(sa, B, T, H, N, "sa");
    check_wkv7_chunk(T, chunk_len);
    check_wkv7_state(s_ckpt, B, H, N, "s_ckpt");
    TORCH_CHECK(s_ckpt.size(2) == T / chunk_len, "s_ckpt must be [B,H,T/chunk,N,N]");
    if (ds_out.has_value()) check_wkv7_state(*ds_out, B, H, N, "ds_out");

    const c10::cuda::CUDAGuard device_guard(r.device());
    auto ds_in = torch::empty({B, H, N, N}, r.options().dtype(torch::kFloat32));
    auto dr = torch::empty_like(r);
    auto dw = torch::empty_like(r);
    auto dk = torch::empty_like(r);
    auto dv = torch::empty_like(r);
    auto da = torch::empty_like(r);
    auto db = torch::empty_like(r);
    bozkurt_ctx ctx = make_ctx();

    const float* ds_out_ptr = ds_out.has_value() ? ds_out->data_ptr<float>() : nullptr;
    const bozkurt_status status = bozkurt_wkv7_backward_state(
        &ctx, r.data_ptr(), w.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(),
        b.data_ptr(), dy.data_ptr(), sa.data_ptr(), s_ckpt.data_ptr(), ds_out_ptr,
        ds_in.data_ptr<float>(), dr.data_ptr(), dw.data_ptr(), dk.data_ptr(),
        dv.data_ptr(), da.data_ptr(), db.data_ptr(), B, T, H, N, chunk_len,
        to_bozkurt_dtype(r.scalar_type()));
    check_status(status, "bozkurt_wkv7_backward_state");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ds_in, dr, dw, dk, dv, da, db};
}

int wkv7_check_dims(
    int64_t B, int64_t T, int64_t H, int64_t N, int64_t chunk_len,
    c10::ScalarType dtype) {
    return static_cast<int>(
        bozkurt_wkv7_check_dims(B, T, H, N, chunk_len, to_bozkurt_dtype(dtype)));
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

    // WKV-7 (RWKV-7 time-mix). Launching the kernels needs a GPU; the size /
    // dims helpers are host-only.
    m.def("wkv7_forward", &wkv7_forward,
          "y, sa, s_ckpt = wkv7_forward(r, w, k, v, a, b, chunk_len)",
          pybind11::arg("r"), pybind11::arg("w"), pybind11::arg("k"),
          pybind11::arg("v"), pybind11::arg("a"), pybind11::arg("b"),
          pybind11::arg("chunk_len") = 16);
    m.def("wkv7_backward", &wkv7_backward,
          "dr..db = wkv7_backward(dy, r, w, k, v, a, b, sa, s_ckpt, chunk_len)",
          pybind11::arg("dy"), pybind11::arg("r"), pybind11::arg("w"),
          pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("a"),
          pybind11::arg("b"), pybind11::arg("sa"), pybind11::arg("s_ckpt"),
          pybind11::arg("chunk_len") = 16);
    m.def("wkv7_forward_state", &wkv7_forward_state,
          "y, s_out = wkv7_forward_state(r, w, k, v, a, b, s_in, chunk_len)",
          pybind11::arg("r"), pybind11::arg("w"), pybind11::arg("k"),
          pybind11::arg("v"), pybind11::arg("a"), pybind11::arg("b"),
          pybind11::arg("s_in"), pybind11::arg("chunk_len") = 16);
    m.def("wkv7_backward_state", &wkv7_backward_state,
          "ds_in, dr..db = wkv7_backward_state(dy, r, w, k, v, a, b, sa, s_ckpt, ds_out, chunk_len)",
          pybind11::arg("dy"), pybind11::arg("r"), pybind11::arg("w"),
          pybind11::arg("k"), pybind11::arg("v"), pybind11::arg("a"),
          pybind11::arg("b"), pybind11::arg("sa"), pybind11::arg("s_ckpt"),
          pybind11::arg("ds_out"), pybind11::arg("chunk_len") = 16);
    m.def("wkv7_state_bytes", &bozkurt_wkv7_state_bytes,
          "fp32 bytes for one [B,H,N,N] state", pybind11::arg("B"),
          pybind11::arg("H"), pybind11::arg("N"));
    m.def("wkv7_checkpoint_bytes", &bozkurt_wkv7_checkpoint_bytes,
          "fp32 bytes for s_ckpt [B,H,T/chunk,N,N] (0 when T % chunk != 0)",
          pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("H"),
          pybind11::arg("N"), pybind11::arg("c") = 16);
    m.def("wkv7_workspace_bytes", &bozkurt_wkv7_workspace_bytes,
          "scratch bytes needed by the kernels (0 in v1)", pybind11::arg("B"),
          pybind11::arg("T"), pybind11::arg("H"), pybind11::arg("N"),
          pybind11::arg("c") = 16);
    m.def("wkv7_check_dims", &wkv7_check_dims,
          "host-only shape/dtype validation (returns bozkurt_status as int)",
          pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("H"),
          pybind11::arg("N"), pybind11::arg("chunk_len"),
          pybind11::arg("dtype") = torch::kFloat32);
}
