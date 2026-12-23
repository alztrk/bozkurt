"""Python tarafi: derlenmis fused RoPE uzantisi + autograd koprusu.

Uzanti ``build/fused_rope_ext`` altinda onceden derlenmis halde durur. Buradaki
yukleyici once hazir modulu dener; istenirse (``BOZKURT_FUSED_ROPE_BUILD=1``)
torch cpp_extension ile JIT derler. Hicbiri olmazsa ``None`` doner ve cagiran
taraf torch yoluna duser.

``BOZKURT_FUSED_ROPE`` ortam degiskeni: ``auto`` (varsayilan; uzanti varsa
native), ``native`` (zorla, yuklenemezse uyari) veya ``torch`` (kapali).
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_BUILD_DIR = _HERE / "build"
_MODULE_NAME = "fused_rope_ext"

_ext = None
_ext_error: Exception | None = None
_load_attempted = False


def _jit_build():
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
    else:
        major, minor = 8, 6
    arch = f"{major}.{minor}"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", arch)
    from torch.utils.cpp_extension import load

    extra_cuda_cflags = [
        "-O3",
        f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}",
    ]
    if os.name == "nt":
        extra_cuda_cflags += ["-Xcompiler", "/Zc:preprocessor"]
    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    return load(
        name=_MODULE_NAME,
        sources=[str(_HERE / "fused_rope.cu"), str(_HERE / "fused_rope.cpp")],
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
        if os.environ.get("BOZKURT_FUSED_ROPE_BUILD", "0") == "1":
            try:
                _ext = _jit_build()
                _ext_error = None
            except Exception as build_exc:  # noqa: BLE001
                _ext_error = build_exc
    return _ext


def backend() -> str:
    return os.environ.get("BOZKURT_FUSED_ROPE", "auto").strip().lower()


def available() -> bool:
    return _load_ext() is not None


def load_error() -> Exception | None:
    return _ext_error


class _RoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _load_ext().forward(x, cos, sin)

    @staticmethod
    def backward(ctx, dy):
        cos, sin = ctx.saved_tensors
        return _load_ext().backward(dy.contiguous(), cos, sin), None, None


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor | None:
    """Native fused RoPE; uzanti/dtype uygun degilse ``None``."""
    if backend() == "torch" or _load_ext() is None:
        return None
    if not x.is_cuda or x.dtype not in (torch.float32, torch.bfloat16):
        return None
    # Tablo kucuk ([1,1,T,D]); x autocast'ta bf16 iken cos/sin fp32 gelebilir.
    if cos.dtype != x.dtype:
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return _RoPEFn.apply(x.contiguous(), cos.contiguous(), sin.contiguous())
