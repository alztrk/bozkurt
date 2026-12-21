"""SwiGLU FFN: down(silu(gate(x)) * up(x)), gate+up tek fused GEMM'de.

Aktivasyon ``silu(gate) * up`` varsayilan olarak torch ile hesaplanir. Ek
olarak ``native/cuda/engine`` altindaki fused SwiGLU CUDA kerneli,
``BOZKURT_FUSED_SWIGLU`` ortam degiskeni ``native`` (veya ``auto``) iken ve
girdi CUDA'dayken denenir; uzanti yuklenemezse bir kez uyarilip torch yoluna
donulur. Varsayilan ``auto``'dur: uzanti VE CUDA girdisi varsa native, aksi
halde torch.
"""

from __future__ import annotations

import importlib.util
import os
import warnings
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.norm import RMSNorm
from bozkurt.model.ternary import make_linear

_NATIVE_MODULE = None
_NATIVE_TRIED = False
_NATIVE_ERROR: Exception | None = None
_NATIVE_WARNED = False

_NATIVE_OPS_PATH = (
    Path(__file__).resolve().parents[3]
    / "native"
    / "cuda"
    / "engine"
    / "swiglu_ops.py"
)


def _requested_backend() -> str:
    return os.environ.get("BOZKURT_FUSED_SWIGLU", "auto").strip().lower()


def _warn_once(message: str) -> None:
    global _NATIVE_WARNED
    if _NATIVE_WARNED:
        return
    _NATIVE_WARNED = True
    warnings.warn(message, RuntimeWarning, stacklevel=3)


def _native_ops():
    """Native ops modulunu (swiglu_ops) tembel yukler; yoksa None."""
    global _NATIVE_MODULE, _NATIVE_TRIED, _NATIVE_ERROR
    backend = _requested_backend()
    if backend not in ("native", "auto"):
        return None
    if _NATIVE_TRIED:
        return _NATIVE_MODULE
    _NATIVE_TRIED = True
    try:
        spec = importlib.util.spec_from_file_location(
            "bozkurt_swiglu_ops", _NATIVE_OPS_PATH
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"swiglu_ops bulunamadi: {_NATIVE_OPS_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NATIVE_MODULE = module
    except Exception as exc:  # noqa: BLE001 - her turlu hata guvenli fallback
        _NATIVE_MODULE = None
        _NATIVE_ERROR = exc
    if _NATIVE_MODULE is None and backend == "native":
        _warn_once(
            "fused SwiGLU CUDA kerneli yuklenemedi; eski (torch) yola donuldu: "
            f"{_NATIVE_ERROR}"
        )
    return _NATIVE_MODULE


def swiglu_activation(gate: Tensor, up: Tensor) -> Tensor:
    """``silu(gate) * up``; native fused kernel uygun oldugunda onu kullanir."""
    if gate.is_cuda:
        native = _native_ops()
        if native is not None:
            out = native.swiglu(gate, up)
            if out is not None:
                return out
    return F.silu(gate) * up


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        ternary = config.ternary_weights
        scheme, ratio = config.quant_scheme, config.quant_ratio
        extra = dict(
            penalty=config.quant_penalty, debias=config.quant_debias,
            ema=config.quant_ema, ewgs=config.quant_ewgs,
            learn_scale=config.quant_learn_scale,
            init_on_lattice=config.quant_init_lattice,
        )
        self.ffn_dim = config.ffn_dim
        self.gate_up_proj = make_linear(
            ternary, config.d_model, 2 * config.ffn_dim, scheme, ratio, **extra
        )
        self.down_proj = make_linear(ternary, config.ffn_dim, config.d_model, scheme, ratio, **extra)
        self.sub_norm = RMSNorm(config.d_model, config.norm_eps) if config.subln else None

    def forward(self, x: Tensor) -> Tensor:
        h = self.sub_norm(x) if self.sub_norm is not None else x
        gate, up = self.gate_up_proj(h).chunk(2, dim=-1)
        return self.down_proj(swiglu_activation(gate, up))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs) -> None:
        # Eski checkpoint uyumlulugu: ayri gate_proj/up_proj agirliklarini birlestir.
        gate_key = f"{prefix}gate_proj.weight"
        up_key = f"{prefix}up_proj.weight"
        fused_key = f"{prefix}gate_up_proj.weight"
        if gate_key in state_dict and up_key in state_dict and fused_key not in state_dict:
            state_dict[fused_key] = torch.cat(
                [state_dict.pop(gate_key), state_dict.pop(up_key)], dim=0
            )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )
