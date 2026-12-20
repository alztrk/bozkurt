"""Fused residual+RMSNorm entegrasyonunun dogruluk kontrolu (eager'e karsi).

Kapsanan yollar:
  - norm-only  : y = RMSNorm(x)
  - residual   : r = x + residual; y = RMSNorm(r)   (r de cikti)

Her iki dtype (fp32, bf16) ve birden cok sekil icin forward, x/residual
gradyani ve agirlik gradyani karsilastirilir. Referans, RMSNorm'un fused
olmayan (eager, fp32 birikimli) yoludur.

Calistirma:
    .venv\\Scripts\\python.exe native/cuda/fused_rmsnorm/check_integration.py
"""

from __future__ import annotations

import os

os.environ["BOZKURT_FUSED_RMSNORM"] = "native"

import torch

from bozkurt.model.norm import RMSNorm

SHAPES = [
    (1, 256, 512),
    (8, 512, 512),
    (16, 1024, 512),
    (1, 256, 768),
    (8, 512, 768),
    (16, 1024, 768),
]
EPS = 1e-5


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).abs().max().item()


def make_pair(n: int, dtype):
    torch.manual_seed(0)
    eager = RMSNorm(n, EPS, fused=False).cuda()
    native = RMSNorm(n, EPS, fused=True).cuda()
    native.load_state_dict(eager.state_dict())
    return eager, native


def check_norm_only(dtype, B, S, N):
    eager, native = make_pair(N, dtype)
    x = torch.randn(B, S, N, device="cuda", dtype=dtype)
    gy = torch.randn(B, S, N, device="cuda", dtype=dtype)

    xe = x.clone().requires_grad_()
    ye = eager(xe)
    (ye * gy).sum().backward()

    xn = x.clone().requires_grad_()
    yn = native(xn)
    (yn * gy).sum().backward()

    return {
        "y": max_abs(yn, ye),
        "dx": max_abs(xn.grad, xe.grad),
        "dw": max_abs(native.weight.grad, eager.weight.grad),
    }


def check_residual(dtype, B, S, N):
    eager, native = make_pair(N, dtype)
    x = torch.randn(B, S, N, device="cuda", dtype=dtype)
    res = torch.randn(B, S, N, device="cuda", dtype=dtype)
    gy = torch.randn(B, S, N, device="cuda", dtype=dtype)
    gr = torch.randn(B, S, N, device="cuda", dtype=dtype)

    xe = x.clone().requires_grad_()
    re = res.clone().requires_grad_()
    r_e = xe + re
    ye = eager(r_e)
    ((ye * gy).sum() + (r_e * gr).sum()).backward()

    xn = x.clone().requires_grad_()
    rn = res.clone().requires_grad_()
    r_n, y_n = native.forward_residual(xn, rn)
    ((y_n * gy).sum() + (r_n * gr).sum()).backward()

    return {
        "y": max_abs(y_n, ye),
        "r": max_abs(r_n, r_e),
        "dx": max_abs(xn.grad, xe.grad),
        "dres": max_abs(rn.grad, re.grad),
        "dw": max_abs(native.weight.grad, eager.weight.grad),
    }


def main() -> int:
    print(f"torch {torch.__version__}  cuda {torch.version.cuda}  "
          f"device {torch.cuda.get_device_name(0)}")
    print(f"eps={EPS}  shapes={SHAPES}")
    failures = 0
    for dtype in (torch.float32, torch.bfloat16):
        tag = str(dtype).split(".")[-1]
        print(f"\n=== {tag} ===")
        for B, S, N in SHAPES:
            no = check_norm_only(dtype, B, S, N)
            re = check_residual(dtype, B, S, N)
            print(f"  B={B:<3d} S={S:<5d} N={N:<4d} "
                  f"| norm  y {no['y']:.3e} dx {no['dx']:.3e} dw {no['dw']:.3e} "
                  f"| res  y {re['y']:.3e} r {re['r']:.3e} "
                  f"dx {re['dx']:.3e} dres {re['dres']:.3e} dw {re['dw']:.3e}")
            if dtype == torch.float32:
                bad = max(no["y"], no["dx"], no["dw"], re["y"], re["r"],
                          re["dx"], re["dres"], re["dw"])
                if not bad < 1e-3:
                    print(f"    HATA: fp32 fark cok buyuk: {bad:.3e}")
                    failures += 1
            else:
                vals = [no["y"], no["dx"], no["dw"], re["y"], re["r"],
                        re["dx"], re["dres"], re["dw"]]
                if any(not torch.isfinite(torch.tensor(v)) for v in vals):
                    print("    HATA: bf16 sonlu olmayan fark")
                    failures += 1
    print("\nSONUC:", "GECTI" if failures == 0 else f"{failures} HATA")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
