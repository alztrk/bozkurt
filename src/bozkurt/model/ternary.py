"""Ternary (1.58-bit) dogrusal katman: satir absmean olcegiyle {-alpha, 0, +alpha}.

Ileri geciste agirlik dequantize edilir; geri yayilim STE (straight-through)
ile gizli fp32 agirliga identity olarak tasinir. Nicemleme agirliktan fp32
olarak hesaplanir (bf16 autocast tuzagina dusmemek icin; bkz. BitBop raporu).
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TernaryLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def quantized_weight(self) -> Tensor:
        w = self.weight.detach().float()
        alpha = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-8)
        return torch.clamp(torch.round(w / alpha), -1.0, 1.0) * alpha

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight
        w_ste = w + (self.quantized_weight() - w.detach()).to(w.dtype)
        return F.linear(x, w_ste)


def make_linear(ternary: bool, in_features: int, out_features: int) -> nn.Module:
    """Config bayragina gore TernaryLinear ya da standart (biassiz) Linear."""
    if ternary:
        return TernaryLinear(in_features, out_features)
    return nn.Linear(in_features, out_features, bias=False)
