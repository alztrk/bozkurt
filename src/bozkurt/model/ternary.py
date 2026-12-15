"""Nicemlenmis (1.58-bit ailesi) dogrusal katmanlar: satir absmean olcegiyle.

Semalar (olcek alpha = satir ortalama mutlak degeri):
- "ternary": {-alpha, 0, +alpha} (BitNet b1.58)
- "dual5":  {-1, -r, 0, +r, +1} * alpha (ara olcek r; kullanici onerisi {0.3, 1})
- "asym":  pozitif taraf alpha katlari (adim alpha, 0..2), negatif taraf
  (r*alpha) katlari (adim r*alpha, alt sinir -2*alpha); r=0.2 ornegiyle toplam
  13 seviye. Asimetrik izgara; toplam seviye sayisi ratio'ya baglidir.
- "asym2": asym + taraf-bazli olcekler (alpha+ pozitif ort. mutlak,
  alpha- negatif ort. mutlak); dagilim asimetrikse uyum saglar.
- "sym13": 13 simetrik seviye, adim alpha/3.
- "sym15": 15 simetrik seviye, satir RMS degerinin 2,5 katinda kirpma.
- "adapt": satir basina {ternary, sym13, asym2} arasindan en dusuk
  MSE + penalty*bit skorunu secer.

Ileri geciste agirlik dequantize edilir; geri yayilim STE ile gizli fp32
agirliga identity olarak tasinir. Nicemleme fp32'de hesaplanir (bf16
autocast tuzagina dusmemek icin; bkz. BitBop raporu).
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import QuantScheme


def _asym2(w: Tensor, ratio: float) -> Tensor:
    pos = w >= 0
    count = pos.sum(dim=1, keepdim=True)
    cnt_pos = count.clamp_min(1)
    cnt_neg = (w.size(1) - count).clamp_min(1)
    alpha_pos = (w.clamp_min(0).sum(dim=1, keepdim=True) / cnt_pos).clamp_min(1e-8)
    alpha_neg = (w.clamp_max(0).sum(dim=1, keepdim=True).neg() / cnt_neg).clamp_min(1e-8)
    q_pos = torch.clamp(torch.round(w / alpha_pos), 0.0, 2.0) * alpha_pos
    step_neg = ratio * alpha_neg
    q_neg = torch.clamp(torch.round(w / step_neg), -2.0 / ratio, 0.0) * step_neg
    return torch.where(pos, q_pos, q_neg)


def quantize_weight(
    w: Tensor, scheme: QuantScheme = "ternary", ratio: float = 0.3, penalty: float = 0.01
) -> Tensor:
    """FP32 ağırlıkları her çıkış satırı için ayrı ölçekle nicemler."""
    if scheme == "asym2":
        return _asym2(w, ratio)
    if scheme == "sym15":
        # A 2.5 RMS clip balanced rounding and tail errors on the 50M weights.
        rms = w.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        step = rms * (2.5 / 7)
        return (w / step).round().clamp(-7, 7) * step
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
    if scheme in ("sym13", "adapt"):
        sym13 = torch.clamp(torch.round(scaled * 3.0), -6.0, 6.0) * (alpha / 3.0)
        if scheme == "sym13":
            return sym13
        candidates = (
            (torch.clamp(torch.round(scaled), -1.0, 1.0) * alpha, math.log2(3)),
            (sym13, math.log2(13)),
            (_asym2(w, ratio), math.log2(3 + math.floor(2.0 / ratio))),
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


class _EwgsSTE(torch.autograd.Function):
    """EWGS (Lee et al. 2021): g_w = g_q * (1 + delta*sign(g_q)*(w-q)/alpha)."""

    @staticmethod
    def forward(ctx, w: Tensor, q: Tensor, alpha: Tensor, delta: float) -> Tensor:
        ctx.save_for_backward(w, q, alpha)
        ctx.delta = delta
        return q

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        w, q, alpha = ctx.saved_tensors
        err = (w.float() - q.float()) / alpha.float()
        factor = 1.0 + ctx.delta * torch.sign(grad_out.float()) * err
        factor = factor.clamp(min=0.1, max=3.0)
        return grad_out * factor.to(grad_out.dtype), None, None, None


def _row_alpha(w: Tensor, scheme: QuantScheme) -> Tensor:
    """EWGS normalizasyonu icin satir olcegi (asym2'de taraf-bazli)."""
    if scheme == "asym2":
        pos = w >= 0
        cnt_pos = pos.sum(dim=1, keepdim=True).clamp_min(1)
        cnt_neg = (w.size(1) - pos.sum(dim=1, keepdim=True)).clamp_min(1)
        alpha_pos = (w.clamp_min(0).sum(dim=1, keepdim=True) / cnt_pos).clamp_min(1e-8)
        alpha_neg = (w.clamp_max(0).sum(dim=1, keepdim=True).neg() / cnt_neg).clamp_min(1e-8)
        return torch.where(pos, alpha_pos, alpha_neg)
    return w.abs().mean(dim=1, keepdim=True).clamp_min(1e-8)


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
        ewgs: float = 0.0,
        learn_scale: bool = False,
        init_on_lattice: bool = False,
    ) -> None:
        super().__init__()
        if learn_scale and scheme not in ("ternary", "sym13"):
            raise ValueError("learn_scale yalniz ternary/sym13 semalariyla kullanilir")
        self.in_features = in_features
        self.out_features = out_features
        self.scheme = scheme
        self.ratio = ratio
        self.penalty = penalty
        self.debias = debias
        self.ema = ema
        self.ewgs = ewgs
        self.learn_scale = learn_scale
        self.init_on_lattice = init_on_lattice
        self.anneal_t = 1.0  # train loop'u anneal adimlarinda gunceller
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        if learn_scale:
            init_alpha = self.weight.detach().abs().mean(dim=1, keepdim=True).clamp_min(1e-8)
            self.log_alpha = nn.Parameter(torch.log(init_alpha))
        if init_on_lattice:
            with torch.no_grad():
                self.weight.copy_(self.quantized_weight())
        if ema > 0.0:
            # Nicemleme hedefi yavas hareket eden EMA'dan: esik salinimini sonumluyor.
            self.register_buffer("ema_weight", self.weight.detach().clone())

    def quantized_weight(self) -> Tensor:
        buffer = getattr(self, "ema_weight", None)
        src = buffer if buffer is not None else self.weight.detach()
        src = src.float()
        if self.learn_scale:
            alpha = torch.exp(self.log_alpha.float())
            scaled = src / alpha
            if self.scheme == "ternary":
                scaled_ste = scaled + (torch.round(scaled) - scaled).detach()
                return torch.clamp(scaled_ste, -1.0, 1.0) * alpha
            scaled3 = scaled * 3.0
            ste3 = scaled3 + (torch.round(scaled3) - scaled3).detach()
            return torch.clamp(ste3, -6.0, 6.0) * (alpha / 3.0)
        return quantize_weight(src, self.scheme, self.ratio, self.penalty)

    @torch.no_grad()
    def resync_after_reinit(self) -> None:
        """Disaridan agirlik yeniden baslatildiginda bagimli durumu senkronlar.

        Transformer residual-init out_proj/down_proj agirliklarini yeniden
        ornekler; learn_scale olcegi, lattice snap ve EMA kopyasi bu agirliga
        gore yeniden turetilmelidir (yoksa olcek bayat kalir).
        """
        if self.learn_scale:
            alpha = self.weight.detach().float().abs().mean(
                dim=1, keepdim=True
            ).clamp_min(1e-8)
            self.log_alpha.copy_(torch.log(alpha).to(self.log_alpha.dtype))
        if self.init_on_lattice:
            self.weight.copy_(self.quantized_weight())
        if hasattr(self, "ema_weight"):
            self.ema_weight.copy_(self.weight.detach())

    @torch.no_grad()
    def update_ema(self) -> None:
        """EMA'yi tek ilerlemede gunceller; train dongusu optimizer adiminda cagirir.

        Eski davranis (forward icinde her cagrida) gradient checkpointing
        recompute'i ve gradient accumulation ile etkileşip katsayiyi
        degistiriyordu; artik ilerleme basina tam bir guncelleme olur.
        """
        if self.ema > 0.0 and hasattr(self, "ema_weight"):
            self.ema_weight.mul_(self.ema).add_(self.weight.detach(), alpha=1.0 - self.ema)

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight
        q = self.quantized_weight()
        if self.learn_scale:
            # Olcek gradyani LSQ benzeri yoldan akar (scaled_ste uretti).
            w_ste = q.to(w.dtype) + (w - w.detach())
        elif self.ewgs > 0.0:
            alpha = _row_alpha(w.detach().float(), self.scheme)
            w_ste = _EwgsSTE.apply(w, q, alpha, self.ewgs)
        else:
            w_ste = w + (q - w.detach()).to(w.dtype)
        if self.anneal_t < 1.0:
            # Kademeli gecis: t=0 saf fp, t=1 tam nicemleme (deger uzayinda).
            w_ste = w + self.anneal_t * (w_ste - w)
        y = F.linear(x, w_ste)
        if self.debias:
            # Satir ortalamasi bias ini sifirla: c = mean(w - q) (sabit terim).
            # Anneal sirasinda debias da ayni katsayiyla girer (t=0 saf FP).
            c = (w.detach().float() - q).mean(dim=1, keepdim=True) * self.anneal_t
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
    ewgs: float = 0.0,
    learn_scale: bool = False,
    init_on_lattice: bool = False,
) -> nn.Module:
    """Config bayragina gore QuantizedLinear ya da standart (biassiz) Linear."""
    if ternary:
        return QuantizedLinear(
            in_features, out_features, scheme=scheme, ratio=ratio,
            penalty=penalty, debias=debias, ema=ema, ewgs=ewgs,
            learn_scale=learn_scale, init_on_lattice=init_on_lattice,
        )
    return nn.Linear(in_features, out_features, bias=False)
