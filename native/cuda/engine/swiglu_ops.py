"""Python tarafi: derlenmis fused SwiGLU uzantisi + autograd koprusu.

Uzanti ``native/cuda/engine/build`` altinda ``bozkurt_cuda_ext`` olarak durur
(bkz. ``build.ps1`` / ``bench.py``). Buradaki yukleyici hazir modulu dener;
yoksa ``available()`` False doner ve cagiran taraf (``bozkurt.model.ffn``)
torch yoluna duser. ``BOZKURT_CUDA_EXT_DIR`` ile baska bir build dizini
gosterilebilir.

Kernel fp32 birikimli; depolama fp32/fp16/bf16 olabilir. Ileri ve geri
yayilim tek C ABI cagrisidir (``bozkurt_swiglu_forward`` /
``bozkurt_swiglu_backward``), autograd baglantisi asagidaki ``_SwiGLUFn``
ile kurulur.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_DEFAULT_BUILD_DIR = _HERE / "build"
_MODULE_NAME = "bozkurt_cuda_ext"

_SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

_ext = None
_ext_error: Exception | None = None
_load_attempted = False


def _build_dir() -> Path:
    """Uzantinin arandigi dizin; ``BOZKURT_CUDA_EXT_DIR`` ile degistirilebilir."""
    return Path(os.environ.get("BOZKURT_CUDA_EXT_DIR", _DEFAULT_BUILD_DIR))


def _load_ext():
    global _ext, _ext_error, _load_attempted
    if _load_attempted:
        return _ext
    _load_attempted = True
    build_dir = _build_dir()
    try:
        sys.path.insert(0, str(build_dir))
        try:
            _ext = importlib.import_module(_MODULE_NAME)
        finally:
            sys.path.remove(str(build_dir))
    except Exception as exc:  # noqa: BLE001 - her turlu yukleme hatasi fallback
        _ext = None
        _ext_error = exc
    return _ext


def _reset() -> None:
    """Yukleme onbellegini temizle (testler ve ortam degisiklikleri icin)."""
    global _ext, _ext_error, _load_attempted
    _ext = None
    _ext_error = None
    _load_attempted = False


def backend() -> str:
    """Istenen yol: ``auto`` (varsayilan), ``native`` veya ``torch``."""
    return os.environ.get("BOZKURT_FUSED_SWIGLU", "auto").strip().lower()


def available() -> bool:
    return _load_ext() is not None


def load_error() -> Exception | None:
    return _ext_error


def _supported(gate: torch.Tensor, up: torch.Tensor) -> bool:
    return (
        gate.is_cuda
        and up.is_cuda
        and gate.device == up.device
        and gate.dtype == up.dtype
        and gate.dtype in _SUPPORTED_DTYPES
        and gate.shape == up.shape
        and gate.numel() > 0
    )


class _SwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        ext = _load_ext()
        ctx.save_for_backward(gate, up)
        return ext.swiglu_forward(gate, up)

    @staticmethod
    def backward(ctx, dout):
        gate, up = ctx.saved_tensors
        dgate, dup = _load_ext().swiglu_backward(dout.contiguous(), gate, up)
        return dgate, dup


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor | None:
    """Fused ``silu(gate) * up``; uzanti/dtype/cihaz uygun degilse ``None``."""
    if _load_ext() is None or not _supported(gate, up):
        return None
    return _SwiGLUFn.apply(gate.contiguous(), up.contiguous())
