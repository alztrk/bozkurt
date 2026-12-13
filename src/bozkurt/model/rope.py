"""RoPE (döner konum kodlaması).

Sorgu ve anahtar vektörlerinin her çifti, konuma göre bir açıyla döndürülür.
Böylece iki vektörün iç çarpımı mutlak konumlara değil, yalnızca konum
farkına (m - n) bağlı olur; model görece mesafeyi konumdan öğrenir.

Uygulama geleneği: boyutun ilk yarısı ile ikinci yarısı eşleştirilir
("rotate half" düzeni). cos/sin, bu düzene uyacak biçimde yarılar
tekrarlanarak üretilir. Frekanslar: theta_i = base^(-2i/head_dim).
"""

import torch
from torch import Tensor, nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        if head_dim <= 0:
            raise ValueError("head_dim pozitif olmali")
        if head_dim % 2 != 0:
            raise ValueError("RoPE icin head_dim cift olmali")
        if base <= 1.0:
            raise ValueError("base 1'den buyuk olmali")
        self.head_dim = head_dim
        inverse_frequency = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inverse_frequency", inverse_frequency, persistent=False)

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
        positions = torch.arange(
            position_offset,
            position_offset + sequence_length,
            device=device,
            dtype=torch.float32,
        )
        frequencies = torch.outer(positions, self.inverse_frequency)
        angles = torch.cat((frequencies, frequencies), dim=-1)[None, None, :, :]
        return angles.cos().to(dtype=dtype), angles.sin().to(dtype=dtype)

    def forward(self, x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        """x: [..., T, head_dim]; cosine/sine cos_sin ciktisi. Boyutlar yayilir (broadcast)."""
        if x.shape[-1] != self.head_dim:
            raise ValueError(f"son boyut {self.head_dim} olmali, gelen: {x.shape[-1]}")
        return apply_rotary_embedding(x, cosine, sine)


def _rotate_half(x: Tensor) -> Tensor:
    first_half, second_half = x.chunk(2, dim=-1)
    return torch.cat((-second_half, first_half), dim=-1)


def apply_rotary_embedding(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    """RoPE donusunu uygular; tablo uretimi RotaryEmbedding'dedir."""
    return x * cosine + _rotate_half(x) * sine
