"""Nicemlenmis (1.58-bit ailesi) dogrusal katmanlar: satir absmean olcegiyle.

Semalar (olcek alpha = satir ortalama mutlak degeri):
- "ternary": {-alpha, 0, +alpha} (BitNet b1.58)
- "dual5":  {-1, -r, 0, +r, +1} * alpha (ara olcek r; kullanici onerisi {0.3, 1})
- "asym":  pozitif taraf alpha katlari (adim alpha, 0..2), negatif taraf
  (r*alpha) katlari (adim r*alpha, -2..0); r=0.2 ornegi. Asimetrik izgara.
- "asym2": asym + taraf-bazli olcekler (alpha+ pozitif ort. mutlak,
  alpha- negatif ort. mutlak); dagilim asimetrikse uyum saglar.
- "adapt": satir basina oran-bozum secimi: adaylar {ternary, simetrik-13,
  asym2} arasindan MSE + penalty*bit skorunu en dusuren (1 bit/satir bayrak).

Ileri geciste agirlik dequantize edilir; geri yayilim STE ile gizli fp32
agirliga identity olarak tasinir. Nicemleme fp32'de hesaplanir (bf16
autocast tuzagina dusmemek icin; bkz. BitBop raporu).
"""

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

QuantScheme = Literal["ternary", "dual5", "asym", "asym2", "adapt"]


def _asym2(w: Tensor, ratio: float) -> Tensor:
    pos = w >= 0
    cnt_pos = pos.sum(dim=1, keepdim=True).clamp(min=1)
    cnt_neg = (~pos).sum(dim=1, keepdim=True).clamp(min=1)
    alpha_pos = (torch.where(pos, w, torch.zeros_like(w)).sum(dim=1, keepdim=True) / cnt_pos).clamp(min=1e-8)
    alpha_neg = (torch.where(pos, torch.zeros_like(w), w.abs()).sum(dim=1, keepdim=True) / cnt_neg).clamp(min=1e-8)
    q_pos = torch.clamp(torch.round(w / alpha_pos), 0.0, 2.0) * alpha_pos
    q_neg = torch.clamp(torch.round(w / (ratio * alpha_neg)), -2.0 / ratio, 0.0) * (ratio * alpha_neg)
    return torch.where(pos, q_pos, q_neg)


def quantize_weight(
    w: Tensor, scheme: QuantScheme = "ternary", ratio: float = 0.3, penalty: float = 0.01
) -> Tensor:
    """fp32 agirlik matrisini semaya gore nicemler (satir absmean olcegi)."""
    alpha = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-8)
    scaled = w / alpha
    if scheme == "ternary":
        return torch.clamp(torch.round(scaled), -1.0, 1.0) * alpha
    if scheme == "dual5":
        mag = scaled.abs()
        q_mag = torch.where(mag < ratio / 2, torch.zeros_like(mag), mag)
        q_mag = torch.where((mag >= ratio / 2) & (mag < (1.0 + ratio) / 2),
                            torch.full_like(mag, ratio), q_mag)
        q_mag = torch.where(mag >= (1.0 + ratio) / 2, torch.ones_like(mag), q_mag)
        return torch.sign(scaled) * q_mag * alpha
    if scheme == "asym":
        q_pos = torch.clamp(torch.round(scaled), 0.0, 2.0) * alpha
        q_neg = torch.clamp(torch.round(scaled / ratio), -2.0 / ratio, 0.0) * (alpha * ratio)
        return torch.where(w >= 0, q_pos, q_neg)
    if scheme == "asym2":
        return _asym2(w, ratio)
    if scheme == "adapt":
        import math

        sym13 = torch.clamp(torch.round(scaled * 3.0), -6.0, 6.0) * (alpha / 3.0)
        candidates = (
            (torch.clamp(torch.round(scaled), -1.0, 1.0) * alpha, math.log2(3)),
            (sym13, math.log2(13)),
            (_asym2(w, ratio), math.log2(13)),
        )
        best_q, best_score = None, None
        for q_cand, bits in candidates:
            score = ((w - q_cand) ** 2).mean(dim=1, keepdim=True) / (alpha**2) + penalty * bits
            if best_q is None:
                best_q, best_score = q_cand, score
            else:
                take = score < best_score
                best_q = torch.where(take, q_cand, best_q)
                best_score = torch.where(take, score, best_score)
        return best_q
    raise ValueError(f"bilinmeyen quant semasi: {scheme!r}")


class QuantizedLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        scheme: QuantScheme = "ternary",
        ratio: float = 0.3,
        penalty: float = 0.01,
        debias: bool = False,
        ema: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scheme = scheme
        self.ratio = ratio
        self.penalty = penalty
        self.debias = debias
        self.ema = ema
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        if ema > 0.0:
            # Nicemleme hedefi yavas hareket eden EMA'dan: esik salinimini sonumluyor.
            self.register_buffer("ema_weight", self.weight.detach().clone())

    def quantized_weight(self) -> Tensor:
        buffer = getattr(self, "ema_weight", None)
        src = buffer if buffer is not None else self.weight.detach()
        return quantize_weight(src.float(), self.scheme, self.ratio, self.penalty)

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight
        if self.training and self.ema > 0.0:
            with torch.no_grad():
                self.ema_weight.mul_(self.ema).add_(w.detach(), alpha=1.0 - self.ema)
        q = self.quantized_weight()
        w_ste = w + (q - w.detach()).to(w.dtype)
        y = F.linear(x, w_ste)
        if self.debias:
            # Satir ortalamasi bias ini sifirla: c = mean(w - q) (sabit terim).
            c = (w.detach().float() - q).mean(dim=1, keepdim=True)
            y = y + (c.t() * x.float().sum(dim=-1, keepdim=True)).to(y.dtype)
        return y


class TernaryLinear(QuantizedLinear):
    """Geriye uyumluluk: klasik ternary sema."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, scheme="ternary")


def make_linear(
    ternary: bool,
    in_features: int,
    out_features: int,
    scheme: QuantScheme = "ternary",
    ratio: float = 0.3,
    penalty: float = 0.01,
    debias: bool = False,
    ema: float = 0.0,
) -> nn.Module:
    """Config bayragina gore QuantizedLinear ya da standart (biassiz) Linear."""
    if ternary:
        return QuantizedLinear(
            in_features, out_features, scheme=scheme, ratio=ratio,
            penalty=penalty, debias=debias, ema=ema,
        )
    return nn.Linear(in_features, out_features, bias=False)
