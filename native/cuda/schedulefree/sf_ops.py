"""Python tarafi: derlenmis fused Schedule-Free AdamW uzantisi.

Uzanti ``build/sf_adamw_ext`` altinda durur; yukleyici once hazir modulu
dener, istenirse (``BOZKURT_SF_BUILD=1``) torch cpp_extension ile JIT derler.
Hicbiri olmazsa ``native_step`` False doner ve cagiran taraf saf PyTorch
yoluna duser.

Kullanim (pilot): ``--native-sf`` bayragi ``set_native_step(native_step)``
cagirir; ayni optimizer sinifi ve ayni state kullanilir.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_BUILD_DIR = _HERE / "build"
_MODULE_NAME = "sf_adamw_ext"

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
        sources=[str(_HERE / "sf_adamw.cu"), str(_HERE / "sf_adamw.cpp")],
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
        if os.environ.get("BOZKURT_SF_BUILD", "0") == "1":
            try:
                _ext = _jit_build()
                _ext_error = None
            except Exception as build_exc:  # noqa: BLE001
                _ext_error = build_exc
    return _ext


def available() -> bool:
    return _load_ext() is not None


def load_error() -> Exception | None:
    return _ext_error


def native_step(p, grad, z, v, ckp1, lr, beta1, beta2, bias_correction2,
                weight_decay, eps) -> bool:
    """Tek parametre icin fused adim; uzanti/dtype uygun degilse False."""
    ext = _load_ext()
    if ext is None:
        return False
    if (p.dtype != torch.float32 or not p.is_cuda
            or not p.is_contiguous() or not grad.is_contiguous()):
        return False
    ext.step(p, grad, z, v, ckp1, lr, beta1, beta2, bias_correction2,
             weight_decay, eps)
    return True
