"""RMSNorm: katman girisini karekose ortalama buyukluguyle olcekler.

LayerNorm'dan farki: ortalama cikarilmaz, yalnizca ikinci moment kullanilir.
Bu, hem daha ucuzdur hem de olcek degismezligi saglar:
RMSNorm(c*x) yaklasik RMSNorm(x) (c > 0, eps etkisi ihmal edilebilirse).
Hesap fp32'de yapilir, cikti girdi dtype'ina cevrilir.

``fused=True`` mevcut en hizli yolu (torch F.rms_norm) kullanir. Ek olarak
``native/cuda/fused_rmsnorm`` altindaki CUDA kerneli, ``BOZKURT_FUSED_RMSNORM``
ortam degiskeni ``native`` (veya ``auto``) iken denenir; kernel yuklenemez/
derlenemezse bir kez uyarilip eski yola donulur. Varsayilan ``torch``'tur.
"""

from __future__ import annotations

import importlib.util
import os
import warnings
from pathlib import Path

import torch
from torch import Tensor, nn

_NATIVE_MODULE = None
_NATIVE_TRIED = False
_NATIVE_ERROR: Exception | None = None
_NATIVE_WARNED = False

_NATIVE_OPS_PATH = (
    Path(__file__).resolve().parents[3]
    / "native"
    / "cuda"
    / "fused_rmsnorm"
    / "fused_ops.py"
)


def _requested_backend() -> str:
    return os.environ.get("BOZKURT_FUSED_RMSNORM", "torch").strip().lower()


def _warn_once(message: str) -> None:
    global _NATIVE_WARNED
    if _NATIVE_WARNED:
        return
    _NATIVE_WARNED = True
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _native_ops():
    """Native ops modulunu (fused_ops) tembel yukler; yoksa None."""
    global _NATIVE_MODULE, _NATIVE_TRIED, _NATIVE_ERROR
    backend = _requested_backend()
    if backend not in ("native", "auto"):
        return None
    if _NATIVE_TRIED:
        return _NATIVE_MODULE
    _NATIVE_TRIED = True
    try:
        spec = importlib.util.spec_from_file_location(
            "bozkurt_fused_rmsnorm_ops", _NATIVE_OPS_PATH
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"fused_ops bulunamadi: {_NATIVE_OPS_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NATIVE_MODULE = module
    except Exception as exc:  # noqa: BLE001 - her turlu hata guvenli fallback
        _NATIVE_MODULE = None
        _NATIVE_ERROR = exc
    if _NATIVE_MODULE is None:
        _warn_once(
            "fused RMSNorm CUDA kerneli yuklenemedi; eski (torch) yola donuldu: "
            f"{_NATIVE_ERROR}"
        )
    return _NATIVE_MODULE


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, fused: bool = False) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim pozitif olmali")
        if eps <= 0:
            raise ValueError("eps pozitif olmali")
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.dim = dim
        self.fused = fused

    def forward(self, x: Tensor) -> Tensor:
        if self.fused:
            if x.is_cuda:
                native = _native_ops()
                if native is not None:
                    out = native.rms_norm(x, self.weight, self.eps)
                    if out is not None:
                        return out
            # Fused kernel yalnizca girdiyle ayni dtype agirlikta devreye girer;
            # agirlik kucuk (dim eleman) oldugu icin cast maliyeti ihmal edilebilir.
            return torch.nn.functional.rms_norm(
                x, (self.dim,), self.weight.to(x.dtype), self.eps
            )
        input_dtype = x.dtype
        x_float = x.float()
        inverse_rms = torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + self.eps)
        normalized = x_float * inverse_rms * self.weight.float()
        return normalized.to(dtype=input_dtype)

    def forward_residual(self, x: Tensor, residual: Tensor) -> tuple[Tensor, Tensor]:
        """r = x + residual; y = norm(r). ``(r, y)`` dondurur.

        Native kernel varsa residual toplama normalize ile tek gecisde
        birlestirilir; yoksa eski yol (ayri toplama + ``forward``) kullanilir.
        """
        if self.fused and x.is_cuda:
            native = _native_ops()
            if native is not None:
                out = native.residual_rms_norm(x, residual, self.weight, self.eps)
                if out is not None:
                    normed, summed = out
                    return summed, normed
        summed = x + residual
        return summed, self.forward(summed)
