"""Build + correctness + benchmark for the fused residual+RMSNorm CUDA extension.

Run with the project venv:
    D:\\projects\\bozkurt\\.venv\\Scripts\\python.exe native/cuda/fused_rmsnorm/bench.py
"""

import os
import subprocess
import sys

# Make sure the arch matches the RTX 3060 (SM86) even if the shell env is empty.
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, "build")

import bozkurt.config as bcfg  # noqa: E402  (project package)


def build_ext():
    os.makedirs(BUILD_DIR, exist_ok=True)
    return load(
        name="fused_rmsnorm_ext",
        sources=[
            os.path.join(HERE, "fused_rmsnorm.cu"),
            os.path.join(HERE, "fused_rmsnorm.cpp"),
        ],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_86,code=sm_86",
            # CUDA 13.x CCCL headers refuse the MSVC traditional preprocessor
            "-Xcompiler", "/Zc:preprocessor",
        ],
        extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        build_directory=BUILD_DIR,
        verbose=True,
    )


def eager_fwd(x, res, w, eps):
    r = x + res
    var = r.pow(2).mean(-1, keepdim=True)
    return r * torch.rsqrt(var + eps) * w


def max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


def check_correctness(ext, dtype, B=8, S=512, N=512, eps=1e-5):
    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(B, S, N, device=dev, dtype=dtype)
    res = torch.randn(B, S, N, device=dev, dtype=dtype)
    w = torch.randn(N, device=dev, dtype=dtype)
    go = torch.randn(B, S, N, device=dev, dtype=dtype)

    # ---- forward: fp32-accumulated eager reference ----
    y_ref = eager_fwd(x.float(), res.float(), w.float(), eps)
    y, rr, rstd = ext.forward(x, res, w, eps)
    fwd_fp32_ref = max_abs(y, y_ref)

    # also compare against a fully dtype-native eager expression
    y_ref_native = eager_fwd(x, res, w, eps)
    fwd_native_ref = max_abs(y, y_ref_native)

    # ---- backward: fp32 autograd reference ----
    xr = x.float().clone().requires_grad_()
    resr = res.float().clone().requires_grad_()
    wr = w.float().clone().requires_grad_()
    yr = eager_fwd(xr, resr, wr, eps)
    yr.backward(go.float())
    dx, dw = ext.backward(go, rr, w, rstd)
    bwd_dx = max_abs(dx, xr.grad)
    bwd_dw = max_abs(dw, wr.grad)

    print(f"  [{str(dtype).split('.')[-1]}] forward  max|fused - eager(fp32)| = {fwd_fp32_ref:.3e}")
    print(f"  [{str(dtype).split('.')[-1]}] forward  max|fused - eager(native)| = {fwd_native_ref:.3e}")
    print(f"  [{str(dtype).split('.')[-1]}] backward max|dx - eager|          = {bwd_dx:.3e}")
    print(f"  [{str(dtype).split('.')[-1]}] backward max|dw - eager|          = {bwd_dw:.3e}")
    return fwd_fp32_ref, bwd_dx


def bench_events(fn, warmup=50, iters=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def run_bench(ext, dtype, B=8, S=512, N=512, eps=1e-5, iters=200):
    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(B, S, N, device=dev, dtype=dtype)
    res = torch.randn(B, S, N, device=dev, dtype=dtype)
    w = torch.randn(N, device=dev, dtype=dtype)
    go = torch.randn(B, S, N, device=dev, dtype=dtype)
    tokens = B * S

    # eager leaves for fwd+bwd (created once; grads accumulate, cost is identical)
    xl = x.clone().requires_grad_()
    rl = res.clone().requires_grad_()
    wl = w.clone().requires_grad_()

    def eager_forward():
        return eager_fwd(x, res, w, eps)

    def eager_fwd_bwd():
        out = eager_fwd(xl, rl, wl, eps)
        out.backward(go)

    def fused_forward():
        return ext.forward(x, res, w, eps)

    def fused_fwd_bwd():
        y, rr, rstd = ext.forward(x, res, w, eps)
        return ext.backward(go, rr, w, rstd)

    ms_eager_f = bench_events(eager_forward, iters=iters)
    ms_fused_f = bench_events(fused_forward, iters=iters)
    ms_eager_fb = bench_events(eager_fwd_bwd, iters=iters)
    ms_fused_fb = bench_events(fused_fwd_bwd, iters=iters)

    def toks(ms):
        return tokens / (ms / 1e3)

    tag = str(dtype).split(".")[-1]
    print(f"\n--- dtype={tag}  B={B} S={S} N={N}  tokens/iter={tokens}  iters={iters} ---")
    print(f"  forward    eager: {ms_eager_f:8.4f} ms  {toks(ms_eager_f):12.1f} tok/s")
    print(f"  forward    fused: {ms_fused_f:8.4f} ms  {toks(ms_fused_f):12.1f} tok/s   speedup {ms_eager_f / ms_fused_f:5.2f}x")
    print(f"  fwd+backwd eager: {ms_eager_fb:8.4f} ms  {toks(ms_eager_fb):12.1f} tok/s")
    print(f"  fwd+backwd fused: {ms_fused_fb:8.4f} ms  {toks(ms_fused_fb):12.1f} tok/s   speedup {ms_eager_fb / ms_fused_fb:5.2f}x")
    return {
        "fwd_eager_ms": ms_eager_f,
        "fwd_fused_ms": ms_fused_f,
        "fb_eager_ms": ms_eager_fb,
        "fb_fused_ms": ms_fused_fb,
    }


def gpu_state():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        )
        print("GPU state:", out.stdout.strip())
    except Exception as e:  # pragma: no cover
        print("nvidia-smi unavailable:", e)


def main():
    print(f"torch {torch.__version__}  cuda {torch.version.cuda}  device {torch.cuda.get_device_name(0)}")
    cfg = bcfg.get_model_config("50m")
    print(f"50m config: d_model={cfg.d_model}  norm_eps={cfg.norm_eps}")
    gpu_state()

    ext = build_ext()
    print("\n=== correctness ===")
    check_correctness(ext, torch.float32, N=cfg.d_model, eps=cfg.norm_eps)
    check_correctness(ext, torch.bfloat16, N=cfg.d_model, eps=cfg.norm_eps)

    print("\n=== benchmark ===")
    run_bench(ext, torch.float32, N=cfg.d_model, eps=cfg.norm_eps)
    run_bench(ext, torch.bfloat16, N=cfg.d_model, eps=cfg.norm_eps)


if __name__ == "__main__":
    main()
