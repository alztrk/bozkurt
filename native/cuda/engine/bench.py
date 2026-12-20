# Build the engine through torch.utils.cpp_extension (ninja), then run
# correctness checks and benchmarks. Intended for a later GPU turn.
#
#   D:\projects\bozkurt\.venv\Scripts\python.exe native\cuda\engine\bench.py
#
# Compile-only smoke test (no GPU work):
#   ...\python.exe native\cuda\engine\bench.py --build-only
import argparse
import math
import os

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")

import torch  # noqa: E402
from torch.utils.cpp_extension import load  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, "build_torch")


def build_ext():
    os.makedirs(BUILD_DIR, exist_ok=True)
    return load(
        name="bozkurt_cuda_ext",
        sources=[
            os.path.join(HERE, "src", "bozkurt_cuda_common.cu"),
            os.path.join(HERE, "src", "bozkurt_workspace.cu"),
            os.path.join(HERE, "src", "bozkurt_swiglu.cu"),
            os.path.join(HERE, "src", "bozkurt_wkv7.cu"),
            os.path.join(HERE, "bindings", "bozkurt_cuda_ext.cpp"),
        ],
        extra_include_paths=[os.path.join(HERE, "include")],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_86,code=sm_86",
            "--expt-relaxed-constexpr",
            # CUDA 13.x CCCL headers refuse the MSVC traditional preprocessor
            "-Xcompiler", "/Zc:preprocessor",
        ],
        extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        build_directory=BUILD_DIR,
        verbose=True,
    )


def reference_swiglu(gate, up):
    return torch.nn.functional.silu(gate) * up


def max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


def check_correctness(ext, dtype, rows=4096, n=512):
    torch.manual_seed(0)
    dev = "cuda"
    gate = torch.randn(rows, n, device=dev, dtype=dtype)
    up = torch.randn(rows, n, device=dev, dtype=dtype)
    dout = torch.randn(rows, n, device=dev, dtype=dtype)

    gate_f = gate.float().clone().requires_grad_()
    up_f = up.float().clone().requires_grad_()
    ref = reference_swiglu(gate_f, up_f)
    ref.backward(dout.float())

    out = ext.swiglu_forward(gate, up)
    dgate, dup = ext.swiglu_backward(dout, gate, up)

    tag = str(dtype).split(".")[-1]
    print(f"  [{tag}] forward max|err| = {max_abs(out, ref):.3e}")
    print(f"  [{tag}] dgate   max|err| = {max_abs(dgate, gate_f.grad):.3e}")
    print(f"  [{tag}] dup     max|err| = {max_abs(dup, up_f.grad):.3e}")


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


def run_bench(ext, dtype, rows=8192, n=4096, iters=200):
    torch.manual_seed(0)
    dev = "cuda"
    gate = torch.randn(rows, n, device=dev, dtype=dtype)
    up = torch.randn(rows, n, device=dev, dtype=dtype)
    dout = torch.randn(rows, n, device=dev, dtype=dtype)
    elems = rows * n

    gate_f = gate.float().clone().requires_grad_()
    up_f = up.float().clone().requires_grad_()

    def eager_fwd():
        return reference_swiglu(gate, up)

    def eager_fwd_bwd():
        reference_swiglu(gate_f, up_f).backward(dout.float())

    def fused_fwd():
        return ext.swiglu_forward(gate, up)

    def fused_fwd_bwd():
        ext.swiglu_backward(dout, gate, up)

    ms_eager_f = bench_events(eager_fwd, iters=iters)
    ms_fused_f = bench_events(fused_fwd, iters=iters)
    ms_eager_fb = bench_events(eager_fwd_bwd, iters=iters)
    ms_fused_fb = bench_events(fused_fwd_bwd, iters=iters)

    def gbs(ms):
        # forward reads 2 buffers and writes 1 (fp32 bytes/elem for the total)
        return (elems * 4 * 3) / (ms / 1e3) / 1e9

    tag = str(dtype).split(".")[-1]
    print(f"\n--- dtype={tag} rows={rows} n={n} elems={elems} iters={iters} ---")
    print(f"  forward eager: {ms_eager_f:8.4f} ms   fused: {ms_fused_f:8.4f} ms   "
          f"speedup {ms_eager_f / ms_fused_f:5.2f}x   ~{gbs(ms_fused_f):7.1f} GB/s")
    print(f"  fwd+bwd eager: {ms_eager_fb:8.4f} ms   fused: {ms_fused_fb:8.4f} ms   "
          f"speedup {ms_eager_fb / ms_fused_fb:5.2f}x")


def reference_wkv7(r, w, k, v, a, b, chunk=16):
    """Sequential WKV-7 reference (kernel decay mapping, fp32 state)."""
    B, T, H, N = r.shape
    rr, kk, vv, aa, bb = (x.float() for x in (r, k, v, a, b))
    ww = torch.exp(-math.exp(-0.5) * torch.sigmoid(w.float()))
    state = torch.zeros(B, H, N, N, device=r.device, dtype=torch.float32)
    out = torch.empty_like(rr)
    sa = torch.empty_like(rr)
    ckpt = torch.empty(B, H, T // chunk, N, N, device=r.device, dtype=torch.float32)
    for t in range(T):
        sat = torch.einsum("bhij,bhj->bhi", state, aa[:, t])
        sa[:, t] = sat
        state = (
            state * ww[:, t].unsqueeze(-2)
            + sat.unsqueeze(-1) * bb[:, t].unsqueeze(-2)
            + vv[:, t].unsqueeze(-1) * kk[:, t].unsqueeze(-2)
        )
        out[:, t] = torch.einsum("bhij,bhj->bhi", state, rr[:, t])
        if (t + 1) % chunk == 0:
            ckpt[:, :, t // chunk] = state
    return out, sa, ckpt


def check_wkv7(ext, dtype, B=2, T=64, H=4, N=64, chunk=16):
    torch.manual_seed(0)
    dev = "cuda"
    shape = (B, T, H, N)
    r, w, k, v, a, b = (torch.randn(shape, device=dev) for _ in range(6))
    args = [x.to(dtype) for x in (r, w, k, v, a, b)]
    y, sa, s_ckpt = ext.wkv7_forward(*args, chunk)
    dy = torch.randn(shape, device=dev, dtype=dtype)
    grads = ext.wkv7_backward(dy, *args, sa, s_ckpt, chunk)

    ref_y, ref_sa, ref_ckpt = reference_wkv7(*args, chunk=chunk)
    ref_bwd = reference_wkv7_backward(dy, *args, ref_sa, ref_ckpt, chunk=chunk)

    tag = str(dtype).split(".")[-1]
    print(f"  [{tag}] y      max|err| = {max_abs(y, ref_y):.3e}")
    print(f"  [{tag}] sa     max|err| = {max_abs(sa, ref_sa):.3e}")
    print(f"  [{tag}] s_ckpt max|err| = {max_abs(s_ckpt, ref_ckpt):.3e}")
    for got, name in zip(grads, ("dr", "dw", "dk", "dv", "da", "db")):
        print(f"  [{tag}] {name}   max|err| = {max_abs(got, getattr(ref_bwd, name)):.3e}")


def reference_wkv7_backward(dy, r, w, k, v, a, b, sa, ckpt, chunk=16):
    """Reverse pass from checkpoints; returns a namespace of gradients."""
    from types import SimpleNamespace

    B, T, H, N = r.shape
    rr, kk, vv, aa, bb, dd = (x.float() for x in (r, k, v, a, b, dy))
    ww = torch.exp(-math.exp(-0.5) * torch.sigmoid(w.float()))
    sig = torch.sigmoid(w.float())
    sa = sa.float()
    P = torch.zeros(B, H, N, N, device=r.device)
    S = torch.zeros(B, H, N, N, device=r.device)
    g = {n: torch.empty(B, T, H, N, device=r.device) for n in ("dr", "dw", "dk", "dv", "da", "db")}
    for t in range(T - 1, -1, -1):
        if (t + 1) % chunk == 0:
            S = ckpt[:, :, t // chunk]
        rt, wt, kt, vt, at, bt, dyt, sat = (x[:, t] for x in (rr, ww, kk, vv, aa, bb, dd, sa))
        g["dr"][:, t] = torch.einsum("bhji,bhj->bhi", S, dyt)
        P = P + dyt.unsqueeze(-1) * rt.unsqueeze(-2)
        S_prev = (S - sat.unsqueeze(-1) * bt.unsqueeze(-2) - vt.unsqueeze(-1) * kt.unsqueeze(-2)) / wt.unsqueeze(-2)
        g["dw"][:, t] = (P * S_prev).sum(dim=-2)
        g["dk"][:, t] = torch.einsum("bhij,bhi->bhj", P, vt)
        g["dv"][:, t] = torch.einsum("bhij,bhj->bhi", P, kt)
        g["db"][:, t] = torch.einsum("bhij,bhi->bhj", P, sat)
        g["da"][:, t] = ((S_prev.transpose(-1, -2) @ P) @ bt.unsqueeze(-1)).squeeze(-1)
        P = P * wt.unsqueeze(-2) + (P @ bt.unsqueeze(-1)) * at.unsqueeze(-2)
        S = S_prev
    g["dw"] = -math.exp(-0.5) * g["dw"] * ww * sig * (1 - sig)
    return SimpleNamespace(**g)


def run_bench_wkv7(ext, dtype, B=4, T=256, H=8, N=64, chunk=16, iters=200):
    torch.manual_seed(0)
    shape = (B, T, H, N)
    args = [torch.randn(shape, device="cuda", dtype=dtype) for _ in range(6)]
    dy = torch.randn(shape, device="cuda", dtype=dtype)
    y, sa, s_ckpt = ext.wkv7_forward(*args, chunk)

    def fwd():
        ext.wkv7_forward(*args, chunk)

    def fwd_bwd():
        ext.wkv7_backward(dy, *args, sa, s_ckpt, chunk)

    ms_f = bench_events(fwd, iters=iters)
    ms_fb = bench_events(fwd_bwd, iters=iters)
    tag = str(dtype).split(".")[-1]
    print(f"\n--- wkv7 dtype={tag} B={B} T={T} H={H} N={N} chunk={chunk} ---")
    print(f"  forward: {ms_f:8.4f} ms   fwd+bwd: {ms_fb:8.4f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true", help="compile, never touch the GPU")
    args = ap.parse_args()

    ext = build_ext()
    if args.build_only:
        print("build ok:", ext)
        return

    info = ext.check_device(0)
    print("device:", info)
    print("\n=== correctness ===")
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        check_correctness(ext, dtype)

    print("\n=== WKV-7 correctness ===")
    for dtype in (torch.float32, torch.bfloat16):
        check_wkv7(ext, dtype)

    print("\n=== benchmark ===")
    for dtype in (torch.float32, torch.bfloat16):
        run_bench(ext, dtype)
        run_bench_wkv7(ext, dtype)


if __name__ == "__main__":
    main()
