"""RoPE (döner konum kodlaması).

Sorgu ve anahtar vektörlerinin her çifti, konuma göre bir açıyla döndürülür.
Böylece iki vektörün iç çarpımı mutlak konumlara değil, yalnızca konum
farkına (m - n) bağlı olur; model görece mesafeyi konumdan öğrenir.

Uygulama geleneği: boyutun ilk yarısı ile ikinci yarısı eşleştirilir
("rotate half" düzeni). cos/sin, bu düzene uyacak biçimde yarılar
tekrarlanarak üretilir. Frekanslar: theta_i = base^(-2i/head_dim).
"""

import math

import torch
from torch import Tensor, nn

import importlib.util
from pathlib import Path

_NATIVE_MODULE = None
_NATIVE_TRIED = False
_NATIVE_OPS_PATH = (
    Path(__file__).resolve().parents[3]
    / "native"
    / "cuda"
    / "fused_rope"
    / "fused_ops.py"
)


def _native_ops():
    """Fused RoPE ops modulunu (fused_ops) tembel yukler; yoksa None."""
    global _NATIVE_MODULE, _NATIVE_TRIED
    if _NATIVE_TRIED:
        return _NATIVE_MODULE
    _NATIVE_TRIED = True
    try:
        spec = importlib.util.spec_from_file_location(
            "bozkurt_fused_rope_ops", _NATIVE_OPS_PATH
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"fused_ops bulunamadi: {_NATIVE_OPS_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _NATIVE_MODULE = module
    except Exception:  # noqa: BLE001 - her turlu hata guvenli fallback
        _NATIVE_MODULE = None
    return _NATIVE_MODULE


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        base: float = 10_000.0,
        scaling_factor: float = 1.0,
        original_max_seq_len: int | None = None,
        beta_fast: float = 32.0,
        beta_slow: float = 1.0,
        use_cache: bool = False,
    ) -> None:
        super().__init__()
        if head_dim <= 0:
            raise ValueError("head_dim pozitif olmali")
        if head_dim % 2 != 0:
            raise ValueError("RoPE icin head_dim cift olmali")
        if base <= 1.0:
            raise ValueError("base 1'den buyuk olmali")
        if scaling_factor < 1.0:
            raise ValueError("scaling_factor 1'den kucuk olamaz")
        self.head_dim = head_dim
        inverse_frequency = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.attention_scale = 1.0
        if scaling_factor > 1.0:
            if original_max_seq_len is None or original_max_seq_len < 1:
                raise ValueError("YaRN olceklemesi icin original_max_seq_len gerekli")
            # NTK-by-parts: yuksek frekanslar (dusuk indeks) oldugu gibi kalir,
            # dusuk frekanslar olcek faktorune bolunerek enterpole edilir.
            count = inverse_frequency.numel()
            low = math.floor(
                head_dim
                * math.log(original_max_seq_len / (beta_fast * 2.0 * math.pi))
                / (2.0 * math.log(base))
            )
            high = math.ceil(
                head_dim
                * math.log(original_max_seq_len / (beta_slow * 2.0 * math.pi))
                / (2.0 * math.log(base))
            )
            low = min(max(low, 0), count - 1)
            high = min(max(high, low + 1), count)
            ramp = (torch.arange(count, dtype=torch.float32) - low) / (high - low)
            interpolation = ramp.clamp(0.0, 1.0)
            interpolated = inverse_frequency / scaling_factor
            inverse_frequency = (
                interpolated * interpolation
                + inverse_frequency * (1.0 - interpolation)
            )
            self.attention_scale = 0.1 * math.log(scaling_factor) + 1.0
        self.register_buffer("inverse_frequency", inverse_frequency, persistent=False)
        self.use_cache = use_cache
        # Ayni parametreli katmanlar tabloyu paylasir (anahtar CPU skalerlerinden).
        self._cache_key_base = (
            head_dim, float(base), float(scaling_factor), original_max_seq_len,
            float(beta_fast), float(beta_slow),
        )

    def cos_sin(
        self,
        sequence_length: int,
        device: torch.device,
        dtype: torch.dtype,
        position_offset: int = 0,
    ) -> tuple[Tensor, Tensor]:
        """[1, 1, T, head_dim] biciminde kosinus/sinus tablolari uretir."""
        if sequence_length <= 0:
            raise ValueError("sequence_length pozitif olmali")
        if position_offset < 0:
            raise ValueError("position_offset negatif olamaz")
        cache_key = None
        if self.use_cache:
            cache_key = (self._cache_key_base, sequence_length, position_offset,
                         str(dtype), str(device))
            hit = _COS_SIN_CACHE.get(cache_key)
            if hit is not None:
                return hit
        positions = torch.arange(
            position_offset,
            position_offset + sequence_length,
            device=device,
            dtype=torch.float32,
        )
        frequencies = torch.outer(positions, self.inverse_frequency)
        angles = torch.cat((frequencies, frequencies), dim=-1)[None, None, :, :]
        cosine = angles.cos() * self.attention_scale
        sine = angles.sin() * self.attention_scale
        result = (cosine.to(dtype=dtype), sine.to(dtype=dtype))
        if cache_key is not None:
            if len(_COS_SIN_CACHE) >= 64:
                _COS_SIN_CACHE.clear()
            _COS_SIN_CACHE[cache_key] = result
        return result

    def forward(self, x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        """x: [..., T, head_dim]; cosine/sine cos_sin ciktisi. Boyutlar yayilir (broadcast)."""
        if x.shape[-1] != self.head_dim:
            raise ValueError(f"son boyut {self.head_dim} olmali, gelen: {x.shape[-1]}")
        return apply_rotary_embedding(x, cosine, sine)


# Paylasilan cos/sin tablolari (yalnizca use_cache=True orneklerde; tablolar
# salt-okunur kullanilir, yerinde degistirilmez).
_COS_SIN_CACHE: dict = {}


def _rotate_half(x: Tensor) -> Tensor:
    first_half, second_half = x.chunk(2, dim=-1)
    return torch.cat((-second_half, first_half), dim=-1)


def apply_rotary_embedding(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    """RoPE donusunu uygular; tablo uretimi RotaryEmbedding'dedir.

    Fused RoPE CUDA kerneli (native/cuda/fused_rope) uygun oldugunda tek
    gecis kullanilir; aksi halde torch elementwise zinciri.
    """
    if x.is_cuda:
        native = _native_ops()
        if native is not None:
            out = native.rope(x, cosine, sine)
            if out is not None:
                return out
    return x * cosine + _rotate_half(x) * sine
