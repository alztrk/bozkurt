"""Saf PyTorch yinelemeli alternatif bloklar: RWKV-7 tarzi WKV-7 ve RG-LRU.

Bu modul C uzantisi/Triton gerektirmeyen, otomatik turevle egitilebilen iki
blok ailesi tanimlar. Ikisi de ``(B, T, C) -> (B, T, C)`` arayuzu sunar ve
``RecurrentDecoder`` ile kucuk bir decoder modele kurulabilir.

RWKV-7 tarzi blok (``RWKV7Block`` = WKV7TimeMix + SquaredReLUFFN)
------------------------------------------------------------------
Delta-rule'lu matris durumu ozyinelemesi (baslik basina ``S in R^{dv x dk}``)::

    kappa_t = S_{t-1} k_t
    delta_t = v_t - a_t * kappa_t
    S_t     = diag(w_t) S_{t-1} + delta_t k_t^T
    y_t     = g_t * (S_t r_t)

burada ``w_t`` log-decay'in sigmoidi (0 < w < 1), ``a_t`` ogrenme orani,
``g_t`` cikis kapisi, ``k`` L2-normalize. Cikis, baslik basina grup-normalize
edilip projeksiyondan gecer; ardindan Squared ReLU kanal-mixing FFN'i gelir.
Token-shift ``mu * x_{t-1} + (1 - mu) * x_t`` (mu ogrenilir).

RWKV-7 makalesine gore BASITLESTIRMELER (bu pilot birebir yeniden uretim degil):
- Zaman karisimi icin tek bir token-shift ``mu``'su var; orijinal RWKV-7 her
  akis (r, k, v, g) icin ayri ``mu`` kullanir.
- ``w`` ve ``a`` deger kanalinda (dv) uygulanir; orijinaldeki
  ``S_t = S_{t-1}(diag(w_t) - a_t^T k_t^T) + v_t k_t^T`` gibi matris carpanli
  tam form yerine duz delta-rule kullanilir.
- Dusuk rankli (LoRA) projeksiyonlar, ekstra kapilar, katman olceklemesi
  (bonus) ve ``w``'nin exp-exp parametrizasyonu yok; sigmoid kullanilir.
- Grup normu baslik basina grupludur (orijinalde tek grup GN kullanilir).

RG-LRU blogu (``RGLRUBlock``; Griffin/Hawk tarzi)
-------------------------------------------------
Kanal basina skaler unutma kapisi ile ustel-agirlikli ozyineleme::

    r_t = a_t * r_{t-1} + sqrt(1 - a_t^2) * (i_t * x_t)
    y_t = g_t * r_t

``a_t = sigmoid(...)`` (0,1) araliginda, ``i_t`` giris kapisi, ``g_t`` cikis
kapisi. ``window`` verilirse blokta RG-LRU'nun yaninda nedensel kayan pencere
dikkati de calisir: Hawk = yalniz RG-LRU, Griffin = RG-LRU + yerel dikkat.

Hiz notu: RG-LRU taramasi parcali paralel tarama (chunked scan) ile yapilir;
RWKV-7 durumu veriye bagimli matris gecisi tasidigi icin zaman uzerinde acik
dongu vardir (saf PyTorch'ta yavastir, bir C uzantisi beklemez).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import VOCAB_SIZE
from bozkurt.model.norm import RMSNorm

BlockKind = Literal["rwkv7", "rglru", "rglru_window"]
BLOCK_KINDS: tuple[str, ...] = ("rwkv7", "rglru", "rglru_window")


# --- Ortak yardimcilar ----------------------------------------------------------


def token_shift(x: Tensor) -> Tensor:
    """Bir onceki konuma kaydirir: x_t -> x_{t-1}; ilk konum kendisiyle kalir."""
    return torch.cat((x[:, :1], x[:, :-1]), dim=1)


def shift_mix(x: Tensor, mu: Tensor) -> Tensor:
    """Token-shift karisimi: mu * x_{t-1} + (1 - mu) * x_t."""
    return x * (1.0 - mu) + token_shift(x) * mu


class GroupNorm(nn.Module):
    """(B, T, C) tensorde konum basina kanal grup normalizasyonu.

    ``F.group_norm`` zaman eksenini de uzamsal boyut sayip ortalama alacagi
    icin (RWKV'de istenmez) elle yazildi: her konumda, her grubun kanallari
    uzerinden ortalama/varyans alinir; ogrenilen agirlik/yanlilik eklenir.
    """

    def __init__(self, dim: int, groups: int, eps: float = 1e-5) -> None:
        super().__init__()
        if dim % groups != 0:
            raise ValueError(f"dim {dim}, groups {groups} ile bolunmeli")
        self.groups = groups
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, channels = x.shape
        h = x.reshape(batch, seq_len, self.groups, channels // self.groups)
        mean = h.mean(dim=-1, keepdim=True)
        var = h.var(dim=-1, keepdim=True, unbiased=False)
        h = (h - mean) * torch.rsqrt(var + self.eps)
        return h.reshape(batch, seq_len, channels) * self.weight + self.bias


# --- RWKV-7 tarzi blok ----------------------------------------------------------


class WKV7TimeMix(nn.Module):
    """Delta-rule'lu WKV-7 ozyinelemesi (bkz. modul docstring'i, basitlestirmeler).

    Durum her baslikta (dv x dk) matristir; zaman uzerinde acik dongu vardir.
    """

    def __init__(self, d_model: int, n_heads: int, eps: float = 1e-5) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model, n_heads ile bolunmeli")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.decay = nn.Linear(d_model, d_model, bias=True)
        self.learning_rate = nn.Linear(d_model, d_model, bias=True)
        self.gate = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.norm = GroupNorm(d_model, groups=n_heads, eps=eps)
        self.shift_mu = nn.Parameter(torch.zeros(d_model))
        with torch.no_grad():
            # w ~ 0.9 (uzun bellek), a ~ 0.5 ile basla.
            self.decay.bias.fill_(2.2)
            self.learning_rate.bias.zero_()
            self.shift_mu.fill_(0.1)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, channels = x.shape
        heads, head_dim = self.n_heads, self.head_dim
        xs = shift_mix(x, self.shift_mu)
        r = self.receptance(xs).reshape(batch, seq_len, heads, head_dim)
        k = F.normalize(self.key(xs).reshape(batch, seq_len, heads, head_dim), dim=-1)
        v = self.value(xs).reshape(batch, seq_len, heads, head_dim)
        w = torch.sigmoid(self.decay(xs)).reshape(batch, seq_len, heads, head_dim)
        a = torch.sigmoid(self.learning_rate(xs)).reshape(
            batch, seq_len, heads, head_dim
        )
        g = torch.sigmoid(self.gate(xs)).reshape(batch, seq_len, heads, head_dim)

        # (B*H, T, D): dongu icinde bmm/baddbmm kullanmak icin basliklari katla.
        r, k, v, w, a, g = (
            t.transpose(1, 2).reshape(batch * heads, seq_len, head_dim)
            for t in (r, k, v, w, a, g)
        )
        state = x.new_zeros(batch * heads, head_dim, head_dim)
        outputs = []
        for t in range(seq_len):
            kt = k[:, t]  # (BH, D)
            kappa = torch.bmm(state, kt.unsqueeze(-1)).squeeze(-1)  # (BH, D)
            delta = v[:, t] - a[:, t] * kappa
            state = state * w[:, t].unsqueeze(-1)  # diag(w) S
            state = torch.baddbmm(
                state, delta.unsqueeze(-1), kt.unsqueeze(-2)
            )  # + delta k^T
            y = torch.bmm(state, r[:, t].unsqueeze(-1)).squeeze(-1)
            outputs.append(g[:, t] * y)
        y = torch.stack(outputs, dim=1)  # (BH, T, D)
        y = y.reshape(batch, heads, seq_len, head_dim).transpose(1, 2)
        y = y.reshape(batch, seq_len, channels)
        return self.output(self.norm(y))


class SquaredReLUFFN(nn.Module):
    """Kanal-mixing FFN: down(relu(up(token-shift(x)))^2) (RWKV-7 tarzi)."""

    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, d_model, bias=False)
        self.shift_mu = nn.Parameter(torch.zeros(d_model))
        with torch.no_grad():
            self.shift_mu.fill_(0.1)

    def forward(self, x: Tensor) -> Tensor:
        xs = shift_mix(x, self.shift_mu)
        return self.down(F.relu(self.up(xs)).square())


class RWKV7Block(nn.Module):
    """RWKV-7 tarzi blok: zaman karisimi (WKV-7) + kanal karisimi (Squared ReLU)."""

    def __init__(
        self, d_model: int, ffn_dim: int, n_heads: int, norm_eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.norm_time = RMSNorm(d_model, norm_eps)
        self.time_mix = WKV7TimeMix(d_model, n_heads, norm_eps)
        self.norm_channel = RMSNorm(d_model, norm_eps)
        self.channel_mix = SquaredReLUFFN(d_model, ffn_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.time_mix(self.norm_time(x))
        return x + self.channel_mix(self.norm_channel(x))


# --- RG-LRU (Griffin/Hawk) blogu -------------------------------------------------


def elementwise_scan(
    decay: Tensor, drive: Tensor, chunk: int = 16
) -> Tensor:
    """r_t = decay_t * r_{t-1} + drive_t eslesmeli taramasini parcali cozer.

    Her kanal bagimsiz oldugundan, bir parca icinde goreli log-urunler
    ``lp_j = sum_{m<=j} log decay_m`` ile kurulur ve
    ``r_j = exp(lp_j) r_onceki + sum_{m<=j} drive_m exp(lp_j - lp_m)``
    hesaplanir. ``m <= j`` icin us negatif olmadigindan tasma olmaz.
    """
    batch, seq_len, channels = decay.shape
    if chunk < 2:
        raise ValueError("chunk en az 2 olmali")
    decay = decay.clamp(min=1e-4)  # log(0)'i engelle
    pad = (-seq_len) % chunk
    if pad:
        decay = F.pad(decay, (0, 0, 0, pad), value=1.0)
        drive = F.pad(drive, (0, 0, 0, pad), value=0.0)
    total = seq_len + pad
    log_decay = decay.log()
    state = decay.new_zeros(batch, channels)
    outputs = []
    lower = torch.tril(
        torch.ones(chunk, chunk, dtype=torch.bool, device=decay.device)
    ).view(1, chunk, chunk, 1)
    for start in range(0, total, chunk):
        drive_c = drive[:, start : start + chunk]  # (B, c, C)
        lp = log_decay[:, start : start + chunk].cumsum(dim=1)  # <= 0
        # weights[j, m] = exp(lp_j - lp_m), yalnizca m <= j (us <= 0)
        rel = lp.unsqueeze(2) - lp.unsqueeze(1)  # (B, j, m, C)
        weights = torch.exp(rel.clamp_max(0.0)) * lower
        contribution = torch.einsum("bjmc,bmc->bjc", weights, drive_c)
        out = contribution + lp.exp() * state.unsqueeze(1)
        outputs.append(out)
        state = out[:, -1]
    return torch.cat(outputs, dim=1)[:, :seq_len]


class RGLRUTimeMix(nn.Module):
    """RG-LRU: r_t = a_t r_{t-1} + sqrt(1-a_t^2)(i_t x_t); y_t = g_t r_t."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.x_proj = nn.Linear(d_model, d_model, bias=False)
        self.input_gate = nn.Linear(d_model, d_model, bias=False)
        self.decay = nn.Linear(d_model, d_model, bias=True)
        self.output_gate = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.decay.bias.fill_(2.0)  # a ~ 0.88 ile basla

    def forward(self, x: Tensor) -> Tensor:
        decay = torch.sigmoid(self.decay(x))
        gate_in = torch.sigmoid(self.input_gate(x))
        gate_out = torch.sigmoid(self.output_gate(x))
        drive = gate_in * self.x_proj(x)
        state = elementwise_scan(decay, drive)
        return self.output(gate_out * state)


class GatedFFN(nn.Module):
    """Gated MLP: down(silu(gate(x)) * up(x)) (Griffin'deki GeGLU benzeri)."""

    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class WindowAttention(nn.Module):
    """Nedensel kayan pencere dikkati (saf PyTorch, maske tabanli)."""

    def __init__(self, d_model: int, n_heads: int, window: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model, n_heads ile bolunmeli")
        if window < 1:
            raise ValueError("window pozitif olmali")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq_len, channels = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(batch, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        pos = torch.arange(seq_len, device=x.device)
        # skor[q, j]: q sorgu, j anahtar; nedensel ve |q - j| < pencere
        allowed = (pos.unsqueeze(1) >= pos.unsqueeze(0)) & (
            pos.unsqueeze(1) - pos.unsqueeze(0) < self.window
        )
        scores = scores.masked_fill(~allowed, float("-inf"))
        y = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(
            batch, seq_len, channels
        )
        return self.output(y)


class RGLRUBlock(nn.Module):
    """RG-LRU blok; ``window`` verilirse yaninda yerel pencere dikkati (Griffin)."""

    def __init__(
        self,
        d_model: int,
        ffn_dim: int,
        n_heads: int,
        window: int | None = None,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.norm_mix = RMSNorm(d_model, norm_eps)
        self.mix = RGLRUTimeMix(d_model)
        self.window = window
        self.norm_attn = RMSNorm(d_model, norm_eps) if window is not None else None
        self.attn = (
            WindowAttention(d_model, n_heads, window) if window is not None else None
        )
        self.norm_ffn = RMSNorm(d_model, norm_eps)
        self.ffn = GatedFFN(d_model, ffn_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mix(self.norm_mix(x))
        if self.attn is not None:
            x = x + self.attn(self.norm_attn(x))
        return x + self.ffn(self.norm_ffn(x))


# --- Konfigurasyon ve decoder -----------------------------------------------------


@dataclass(frozen=True)
class RecurrentConfig:
    """Kucuk yinelemeli decoder yapilandirmasi (dense ModelConfig'in muadili)."""

    kind: BlockKind
    d_model: int
    n_layers: int
    ffn_dim: int
    n_heads: int = 2
    window: int | None = None
    vocab_size: int = VOCAB_SIZE
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.kind not in BLOCK_KINDS:
            raise ValueError(f"bilinmeyen blok turu: {self.kind}")
        if self.d_model <= 0 or self.n_layers <= 0 or self.ffn_dim <= 0:
            raise ValueError("boyutlar pozitif olmali")
        if self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError("d_model, n_heads ile bolunmeli")
        if self.kind == "rglru_window" and self.window is None:
            raise ValueError("rglru_window icin window gerekli")
        if self.window is not None and self.window < 1:
            raise ValueError("window pozitif olmali")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def parameter_count(self) -> int:
        """Analitik parametre sayisi (RecurrentDecoder.parameter_count ile dogrulanir).

        Katman basina:
        - rwkv7: WKV7TimeMix 7d^2+5d (2 bias'li projeksiyon, GN 2d, shift mu d),
          FFN 2d f+d, iki RMSNorm 2d -> 7d^2 + 2df + 8d
        - rglru: RG-LRU 5d^2+d (decay bias'li), gated FFN 3df, iki RMSNorm 2d
          -> 5d^2 + 3df + 3d; pencere dikkati varsa +4d^2 (QKV+cikis) +d (norm)
        """
        d, f, layers = self.d_model, self.ffn_dim, self.n_layers
        if self.kind == "rwkv7":
            per_layer = 7 * d * d + 2 * d * f + 8 * d
        else:
            per_layer = 5 * d * d + 3 * d * f + 3 * d
            if self.kind == "rglru_window":
                per_layer += 4 * d * d + d
        return layers * per_layer + self.vocab_size * d + d


class RecurrentDecoder(nn.Module):
    """Kucuk decoder: tied gomme + N yinelemeli blok + final norm + LM basligi."""

    def __init__(self, config: RecurrentConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            self._make_block() for _ in range(config.n_layers)
        )
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.apply(self._initialize_weights)
        self._initialize_residual_projections()

    def _make_block(self) -> nn.Module:
        cfg = self.config
        if cfg.kind == "rwkv7":
            return RWKV7Block(cfg.d_model, cfg.ffn_dim, cfg.n_heads, cfg.norm_eps)
        return RGLRUBlock(
            cfg.d_model,
            cfg.ffn_dim,
            cfg.n_heads,
            window=cfg.window if cfg.kind == "rglru_window" else None,
            norm_eps=cfg.norm_eps,
        )

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _initialize_residual_projections(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and name.endswith(("output", "down")):
                nn.init.normal_(module.weight, mean=0.0, std=residual_std)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids [batch, sequence] biciminde olmali")
        hidden = self.token_embedding(input_ids)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_norm(hidden)
        return F.linear(hidden, self.token_embedding.weight)
