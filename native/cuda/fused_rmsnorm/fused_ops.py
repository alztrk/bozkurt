"""Python tarafi: derlenmis fused residual+RMSNorm uzantisi + autograd koprusu.

Uzanti ``build/fused_rmsnorm_ext`` altinda onceden derlenmis halde durur
(bkz. bench.py / run_bench.ps1). Buradaki yukleyici once hazir modulu dener;
istenirse (``BOZKURT_FUSED_RMSNORM_BUILD=1``) torch cpp_extension ile JIT
derler. Hicbiri olmazsa ``None`` doner ve cagiran taraf eski yola duser.

CUDA kerneli fp32 birikimli; agirlik ve aktivasyon ayni dtype'ta (fp32/bf16)
verilir. Modul agirligi egitimde fp32 parametredir; cekirdege x dtype'inda
kopyasi verilir, geri yayilimda biriken fp32 dw dogrudan parametreye doner.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_BUILD_DIR = _HERE / "build"
_MODULE_NAME = "fused_rmsnorm_ext"

_ext = None
_ext_error: Exception | None = None
_load_attempted = False


def _jit_build():
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
    else:
        major, minor = 8, 6
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    from torch.utils.cpp_extension import load

    extra_cuda_cflags = [
        "-O3",
        f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}",
    ]
    if os.name == "nt":
        # CUDA 13.x CCCL basliklari MSVC'nin geleneksel on-islayicisini reddeder.
        extra_cuda_cflags += ["-Xcompiler", "/Zc:preprocessor"]
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    return load(
        name=_MODULE_NAME,
        sources=[
            str(_HERE / "fused_rmsnorm.cu"),
            str(_HERE / "fused_rmsnorm.cpp"),
        ],
        extra_cuda_cflags=extra_cuda_cflags,
        extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        build_directory=str(_BUILD_DIR),
        verbose=False,
    )


def _load_ext():
    global _ext, _ext_error, _load_attempted
    if _load_attempted:
        return _ext
    _load_attempted = True
    try:
        sys.path.insert(0, str(_BUILD_DIR))
        try:
            _ext = importlib.import_module(_MODULE_NAME)
        finally:
            sys.path.remove(str(_BUILD_DIR))
    except Exception as exc:  # noqa: BLE001 - her turlu yukleme hatasi fallback
        _ext = None
        _ext_error = exc
        if os.environ.get("BOZKURT_FUSED_RMSNORM_BUILD", "0") == "1":
            try:
                _ext = _jit_build()
                _ext_error = None
            except Exception as build_exc:  # noqa: BLE001
                _ext_error = build_exc
    return _ext


def backend() -> str:
    """Secilen yol: ``torch`` (mevcut en hizli), ``native`` veya ``auto``."""
    return os.environ.get("BOZKURT_FUSED_RMSNORM", "torch").strip().lower()


def available() -> bool:
    return _load_ext() is not None


def load_error() -> Exception | None:
    return _ext_error


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        ext = _load_ext()
        y, rr, rstd = ext.forward(x, None, weight.to(x.dtype), eps)
        ctx.save_for_backward(rr, rstd, weight)
        return y

    @staticmethod
    def backward(ctx, dy):
        rr, rstd, weight = ctx.saved_tensors
        dx, dw = _load_ext().backward(dy.contiguous(), rr, weight.to(dy.dtype), rstd)
        return dx, dw.to(weight.dtype), None


class _ResidualRMSNormFn(torch.autograd.Function):
    """r = x + residual; y = RMSNorm(r). Iki cikti: y ve r (x dtype'inda).

    r de artik akisin parcasi oldugu icin geri yayilimda dr gelir; toplam
    gradyan hem x hem residual'a ayni sekilde (dx + dr) yazilir.
    """

    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        ext = _load_ext()
        y, rr, rstd = ext.forward(x, residual, weight.to(x.dtype), eps)
        ctx.save_for_backward(rr, rstd, weight)
        ctx.set_materialize_grads(False)
        return y, rr.to(x.dtype).view(x.shape)

    @staticmethod
    def backward(ctx, dy, dr):
        rr, rstd, weight = ctx.saved_tensors
        dx, dw = _load_ext().backward(dy.contiguous(), rr, weight.to(dy.dtype), rstd)
        if dr is not None:
            dx = dx + dr
        return dx, dx, dw.to(weight.dtype), None


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    """Native RMSNorm (residual yok). Uzanti yoksa ``None``."""
    if _load_ext() is None:
        return None
    return _RMSNormFn.apply(x.contiguous(), weight, eps)


def residual_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Native fused residual+RMSNorm; ``(y, r)``. Uzanti yoksa ``None``."""
    if _load_ext() is None:
        return None
    return _ResidualRMSNormFn.apply(x.contiguous(), residual.contiguous(), weight, eps)
