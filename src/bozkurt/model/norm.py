"""RMSNorm: katman girisini karekose ortalama buyukluguyle olcekler.

LayerNorm'dan farki: ortalama cikarilmaz, yalnizca ikinci moment kullanilir.
Bu, hem daha ucuzdur hem de olcek degismezligi saglar:
RMSNorm(c*x) yaklasik RMSNorm(x) (c > 0, eps etkisi ihmal edilebilirse).
Hesap fp32'de yapilir, cikti girdi dtype'ina cevrilir.
"""

import torch
from torch import Tensor, nn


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
