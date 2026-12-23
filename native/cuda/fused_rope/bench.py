"""Build + correctness + benchmark for the fused RoPE CUDA extension.

Run with the project venv:
    python native/cuda/fused_rope/bench.py

BOZKURT_FUSED_ROPE_BUILD=1 ile derlenir (torch cpp_extension).
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import fused_ops  # noqa: E402


def _rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def eager_rope(x, cos, sin):
    return x * cos + _rotate_half(x) * sin


def max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


def correctness(dtype, B=8, H=12, T=512, D=64):
    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(B, H, T, D, device=dev, dtype=dtype)
    angles = torch.randn(1, 1, T, D // 2, device=dev)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1)
    if dtype != torch.float32:
        cos, sin = cos.to(dtype), sin.to(dtype)
    go = torch.randn(B, H, T, D, device=dev, dtype=dtype)

    # ileri
    y_ref = eager_rope(x.float(), cos.float(), sin.float())
    y = fused_ops._RoPEFn.apply(x, cos, sin)
    fwd = max_abs(y, y_ref)

    # geri: otomatik turev referansi
    xr = x.float().clone().requires_grad_()
    eager_rope(xr, cos.float(), sin.float()).backward(go.float())
    xg = x.clone().requires_grad_()
    fused_ops._RoPEFn.apply(xg, cos, sin).backward(go)
    bwd = max_abs(xg.grad, xr.grad)

    tag = str(dtype).split(".")[-1]
    print(f"  [{tag}] fwd max|fused - eager| = {fwd:.3e} | bwd max|dx - eager| = {bwd:.3e}")
    return fwd, bwd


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


def bench(dtype, B=8, H=12, T=512, D=64):
    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(B, H, T, D, device=dev, dtype=dtype)
    angles = torch.randn(1, 1, T, D // 2, device=dev)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(dtype)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(dtype)
    go = torch.randn(B, H, T, D, device=dev, dtype=dtype)
    x.requires_grad_()
    x2 = x.detach().clone().requires_grad_()

    ms_eager_f = bench_events(lambda: eager_rope(x, cos, sin))

    def eager_fb():
        eager_rope(x, cos, sin).backward(go)

    ms_eager_fb = bench_events(eager_fb)

    ms_fused_f = bench_events(lambda: fused_ops._RoPEFn.apply(x2, cos, sin))

    def fused_fb():
        fused_ops._RoPEFn.apply(x2, cos, sin).backward(go)

    ms_fused_fb = bench_events(fused_fb)

    tag = str(dtype).split(".")[-1]
    print(f"\n--- dtype={tag} B={B} H={H} T={T} D={D} iters=200 ---")
    print(f"  fwd      eager: {ms_eager_f:7.4f} ms | fused: {ms_fused_f:7.4f} ms | "
          f"speedup {ms_eager_f / ms_fused_f:5.2f}x")
    print(f"  fwd+bwd  eager: {ms_eager_fb:7.4f} ms | fused: {ms_fused_fb:7.4f} ms | "
          f"speedup {ms_eager_fb / ms_fused_fb:5.2f}x")
    return ms_eager_f, ms_fused_f, ms_eager_fb, ms_fused_fb


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("GPU gerekli")
    if not fused_ops.available():
        raise SystemExit(f"Uzanti yuklenemedi: {fused_ops.load_error()}")
    print("=== correctness ===")
    correctness(torch.float32)
    correctness(torch.bfloat16)
    print("\n=== benchmark ===")
    bench(torch.float32)
    bench(torch.bfloat16)
    print("ROPE_BENCH_TAMAM")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
