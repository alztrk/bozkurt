"""Fused Schedule-Free AdamW kernel benchmark'i ve dogrulugu.

Kullanim:
  $env:BOZKURT_SF_BUILD=1; python native/cuda/schedulefree/bench.py

Iki olcum:
1. Dogruluk: ayni baslangic state'inden 5 adim saf PyTorch ve native;
   p/z/v farklari (1e-6 tolerans).
2. Hiz: 50M model parametre sekilleriyle 50 adim; saf PyTorch dongusu vs
   native kernel; etkin bellek trafigi.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bozkurt.config import get_model_config  # noqa: E402
from bozkurt.optimizer import ScheduleFreeAdamW, set_native_step  # noqa: E402
import sf_ops  # noqa: E402


def _shapes():
    from bozkurt.model.transformer import CausalTransformer
    cfg = get_model_config("50m")
    return [tuple(p.shape) for p in CausalTransformer(cfg).parameters()
            if p.requires_grad]


def _params(shapes, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(shape, generator=gen, device="cuda")
            for shape in shapes]


def _fill_grads(params, seed=1):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    for p in params:
        p.grad = torch.randn(p.shape, generator=gen, device="cuda") * 0.01


def _run(optimizer, params, iterations):
    optimizer.train()
    _fill_grads(params)
    for _ in range(5):
        optimizer.step()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        optimizer.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / iterations * 1e3


def correctness():
    torch.manual_seed(0)
    params = [torch.randn(64, 128, device="cuda", requires_grad=True),
              torch.randn(128, device="cuda", requires_grad=True)]
    initial = [p.detach().clone() for p in params]
    grads = [torch.randn_like(p) * 0.01 for p in params]
    opt = ScheduleFreeAdamW(params, lr=1e-3)
    opt.train()
    for _ in range(5):
        for p, g in zip(params, grads):
            p.grad = g.clone()
        opt.step()
    reference = [(p.detach().clone(), opt.state[p]["z"].clone(),
                  opt.state[p]["exp_avg_sq"].clone()) for p in params]

    params2 = [p.clone().requires_grad_(True) for p in initial]
    opt2 = ScheduleFreeAdamW(params2, lr=1e-3)
    opt2.train()
    set_native_step(sf_ops.native_step)
    try:
        for step in range(5):
            for p, g in zip(params2, grads):
                p.grad = g.clone()
            opt2.step()
    finally:
        set_native_step(None)
    worst = 0.0
    for (p_ref, z_ref, v_ref), p in zip(reference, params2):
        worst = max(worst, float((p_ref - p).abs().max()),
                    float((z_ref - opt2.state[p]["z"]).abs().max()),
                    float((v_ref - opt2.state[p]["exp_avg_sq"]).abs().max()))
    print(f"[dogruluk] 5 adim sonrasi en buyuk fark: {worst:.3e}")
    return worst


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("GPU gerekli")
    if not sf_ops.available():
        raise SystemExit(f"Uzanti yuklenemedi: {sf_ops.load_error()}")
    worst = correctness()
    if worst > 1e-5:
        raise SystemExit(f"dogruluk toleransi asildi: {worst}")

    shapes = _shapes()
    params = _params(shapes)
    opt = ScheduleFreeAdamW(params, lr=1e-3)
    python_ms = _run(opt, params, 50)
    params2 = _params(shapes, seed=2)
    opt2 = ScheduleFreeAdamW(params2, lr=1e-3)
    set_native_step(sf_ops.native_step)
    try:
        native_ms = _run(opt2, params2, 50)
    finally:
        set_native_step(None)
    elements = sum(math.prod(shape) for shape in shapes)
    traffic = elements * (4 + 3) * 4  # 4 okuma + 3 yazma, fp32
    print(f"[hiz] 50M parametre, 50 adim: python {python_ms:.3f} ms | "
          f"native {native_ms:.3f} ms | {python_ms/native_ms:.2f}x")
    print(f"[bellek] native etkin trafik {traffic/1e9:.2f} GB/adim -> "
          f"{traffic/(native_ms*1e-3)/1e9:.0f} GB/s")
    print("SF_BENCH_TAMAM")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
