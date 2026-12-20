"""WKV-7 (RWKV-7 time-mix) icin saf PyTorch referans.

CUDA kernel'i (`native/cuda/engine/src/bozkurt_wkv7.cu`) ile ayni ozyinelemeyi
kullanir; GPU olmadan dogruluk karsilastirmasi ve gradient kontrolu icin:

    S_t = S_{t-1} * diag(w_t) + (S_{t-1} a_t) b_t^T + k_t v_t^T
    y_t = S_t r_t

`w_t` carpani (0, 1] araliginda bir decay'dir. Kernel onu log-space girdiden
`w = exp(-exp(-0.5) * sigmoid(w_raw))` ile uretir (`wkv7_decay`); upstream demo
metninin saf torch dalinda ise `w = exp(-exp(w_raw))` kullanilir
(`wkv7_decay_demo`, yalnizca karsilastirma icin). Bu moduldeki tum fp32/fp64
hesaplar CPU'da yapilir, hicbir CUDA cagrisi yoktur.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

W_SCALE = -0.6065306597  # -exp(-0.5)

__all__ = [
    "W_SCALE",
    "Wkv7Forward",
    "Wkv7Backward",
    "RWKV7TimeMixRef",
    "wkv7_decay",
    "wkv7_decay_demo",
    "wkv7_core",
    "wkv7_forward_ref",
    "wkv7_backward_ref",
]


def wkv7_decay(w_raw: torch.Tensor) -> torch.Tensor:
    """Kernel'deki decay: w = exp(W_SCALE * sigmoid(w_raw)), w in [0.545, 1]."""
    return torch.exp(W_SCALE * torch.sigmoid(w_raw))


def wkv7_decay_demo(w_raw: torch.Tensor) -> torch.Tensor:
    """Demo'nun saf torch dalindaki decay: w = exp(-exp(w_raw))."""
    return torch.exp(-torch.exp(w_raw))


def _acc_dtype(dtype: torch.dtype) -> torch.dtype:
    return dtype if dtype in (torch.float32, torch.float64) else torch.float32


@dataclass
class Wkv7Forward:
    y: torch.Tensor       # [B,T,H,N], girdi dtype'i (kernel gibi)
    sa: torch.Tensor      # [B,T,H,N], hesap dtype'i
    s_ckpt: torch.Tensor  # [B,H,T//chunk,N,N], her chunk sonundaki S
    s_out: torch.Tensor   # [B,H,N,N], T token sonundaki S


@dataclass
class Wkv7Backward:
    dr: torch.Tensor
    dw: torch.Tensor      # w_raw'a gore (zincir kurali dahil)
    dk: torch.Tensor
    dv: torch.Tensor
    da: torch.Tensor
    db: torch.Tensor
    ds_in: torch.Tensor   # [B,H,N,N], ilk state'e gore gradyan


def wkv7_core(
    r: torch.Tensor,
    w: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Saf ozyineleme; `w` dogrudan carpan decay'dir.

    r,w,k,v,a,b: [B,T,H,N]. Dondurur: (out [B,T,H,N], son state [B,H,N,N]).
    """
    B, T, H, N = r.shape
    acc = _acc_dtype(r.dtype)
    r, w, k, v, a, b = (x.to(acc) for x in (r, w, k, v, a, b))
    S = torch.zeros(B, H, N, N, dtype=acc, device=r.device)
    if state is not None:
        S = state.to(acc).clone()
    out = torch.empty(B, T, H, N, dtype=acc, device=r.device)
    for t in range(T):
        wt, at, bt, kt, vt, rt = (x[:, t] for x in (w, a, b, k, v, r))
        sat = torch.einsum("bhij,bhj->bhi", S, at)
        S = (
            S * wt.unsqueeze(-2)
            + sat.unsqueeze(-1) * bt.unsqueeze(-2)
            + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        )
        out[:, t] = torch.einsum("bhij,bhj->bhi", S, rt)
    return out, S


def wkv7_forward_ref(
    r: torch.Tensor,
    w_raw: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    state: torch.Tensor | None = None,
    chunk_len: int = 16,
) -> Wkv7Forward:
    """`bozkurt_wkv7_forward(_state)` ile ayni sira: sa ve chunk checkpoint'lari."""
    B, T, H, N = r.shape
    orig_dtype = r.dtype
    acc = _acc_dtype(r.dtype)
    r, k, v, a, b = (x.to(acc) for x in (r, k, v, a, b))
    w = wkv7_decay(w_raw.to(acc))

    S = torch.zeros(B, H, N, N, dtype=acc, device=r.device)
    if state is not None:
        S = state.to(acc).clone()
    y = torch.empty(B, T, H, N, dtype=acc, device=r.device)
    sa = torch.empty(B, T, H, N, dtype=acc, device=r.device)
    nchunks = T // chunk_len
    s_ckpt = torch.empty(B, H, nchunks, N, N, dtype=acc, device=r.device)

    for t in range(T):
        wt, at, bt, kt, vt, rt = (x[:, t] for x in (w, a, b, k, v, r))
        sat = torch.einsum("bhij,bhj->bhi", S, at)
        sa[:, t] = sat
        S = (
            S * wt.unsqueeze(-2)
            + sat.unsqueeze(-1) * bt.unsqueeze(-2)
            + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        )
        y[:, t] = torch.einsum("bhij,bhj->bhi", S, rt)
        if (t + 1) % chunk_len == 0:
            s_ckpt[:, :, t // chunk_len] = S

    return Wkv7Forward(y=y.to(orig_dtype), sa=sa, s_ckpt=s_ckpt, s_out=S)


def wkv7_backward_ref(
    dy: torch.Tensor,
    r: torch.Tensor,
    w_raw: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    s_ckpt: torch.Tensor,
    ds_out: torch.Tensor | None = None,
    chunk_len: int = 16,
) -> Wkv7Backward:
    """`bozkurt_wkv7_backward(_state)` ile ayni ters tarama.

    Checkpoint'lerden state geri sarilir; `ds_out` verilirse son state'ten
    `ds_in` (ilk state gradyani) tasinir. Matematiksel olarak otomatik
    turevle ayni sonucu vermelidir.
    """
    B, T, H, N = r.shape
    acc = _acc_dtype(r.dtype)
    r, k, v, a, b, dy = (x.to(acc) for x in (r, k, v, a, b, dy))
    sa = sa.to(acc)
    w_raw = w_raw.to(acc)
    w = wkv7_decay(w_raw)
    sig = torch.sigmoid(w_raw)

    P = torch.zeros(B, H, N, N, dtype=acc, device=r.device)
    if ds_out is not None:
        P = ds_out.to(acc).clone()
    S = torch.zeros(B, H, N, N, dtype=acc, device=r.device)

    grads = {
        name: torch.empty(B, T, H, N, dtype=acc, device=r.device)
        for name in ("dr", "dw", "dk", "dv", "da", "db")
    }

    for t in range(T - 1, -1, -1):
        if (t + 1) % chunk_len == 0:
            S = s_ckpt[:, :, t // chunk_len].to(acc)
        rt, wt, kt, vt, at, bt, dyt, sat = (
            x[:, t] for x in (r, w, k, v, a, b, dy, sa)
        )

        # y_t = S_t r_t
        grads["dr"][:, t] = torch.einsum("bhji,bhj->bhi", S, dyt)
        P = P + dyt.unsqueeze(-1) * rt.unsqueeze(-2)

        # S_{t-1} = (S_t - b sa^T - v k^T) diag(1/w)
        S_prev = (
            S
            - sat.unsqueeze(-1) * bt.unsqueeze(-2)
            - vt.unsqueeze(-1) * kt.unsqueeze(-2)
        ) / wt.unsqueeze(-2)

        grads["dw"][:, t] = (P * S_prev).sum(dim=-2)
        grads["dk"][:, t] = torch.einsum("bhij,bhi->bhj", P, vt)
        grads["dv"][:, t] = torch.einsum("bhij,bhj->bhi", P, kt)
        grads["db"][:, t] = torch.einsum("bhij,bhi->bhj", P, sat)
        sp = S_prev.transpose(-1, -2) @ P
        grads["da"][:, t] = (sp @ bt.unsqueeze(-1)).squeeze(-1)

        # P_{t-1} = P_t diag(w) + (P_t b) a^T
        P = P * wt.unsqueeze(-2) + (P @ bt.unsqueeze(-1)) * at.unsqueeze(-2)
        S = S_prev

    # w_raw zincir kurali (kernel ile ayni).
    grads["dw"] = W_SCALE * grads["dw"] * w * sig * (1 - sig)
    return Wkv7Backward(**grads, ds_in=P)


class RWKV7TimeMixRef(nn.Module):
    """RWKV-7 x070 time-mix'in saf PyTorch kopyasi (kernel disi kisimlar).

    Demo'daki akis: token-shift -> r/w/k/v/a/g projeksiyonlari, k grup
    normalizasyonu, w log-decay, a ogrenme orani, WKV-7 cekirdegi, cikti grup
    normalizasyonu, r-k-v residual ve g gate'i. `v_first` (katman-0 value
    residual) kapsam disidir.
    """

    def __init__(self, n_embd: int, head_size: int = 64, low_rank: int = 32) -> None:
        super().__init__()
        assert n_embd % head_size == 0
        self.n_head = n_embd // head_size
        self.head_size = head_size
        C = n_embd
        H = self.n_head

        for name in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "w0", "a0", "k_k", "k_a"):
            setattr(self, name, nn.Parameter(torch.empty(1, 1, C)))
        self.w1 = nn.Parameter(torch.empty(C, low_rank))
        self.w2 = nn.Parameter(torch.empty(low_rank, C))
        self.a1 = nn.Parameter(torch.empty(C, low_rank))
        self.a2 = nn.Parameter(torch.empty(low_rank, C))
        self.g1 = nn.Parameter(torch.empty(C, low_rank))
        self.g2 = nn.Parameter(torch.empty(low_rank, C))
        self.r_k = nn.Parameter(torch.empty(H, head_size))

        self.receptance = nn.Linear(C, C, bias=False)
        self.key = nn.Linear(C, C, bias=False)
        self.value = nn.Linear(C, C, bias=False)
        self.output = nn.Linear(C, C, bias=False)
        self.ln_x = nn.GroupNorm(H, C, eps=64e-5)

        bound = 0.1
        with torch.no_grad():
            for p in self.parameters():
                p.uniform_(-bound, bound)
            for p in (self.x_r, self.x_w, self.x_k, self.x_v, self.x_a, self.x_g, self.k_k):
                p.fill_(1.0)
            self.k_a.fill_(0.0)
            self.r_k.fill_(0.01)
            self.w0.fill_(-1.0)
            self.a0.fill_(0.0)
            self.ln_x.weight.fill_(1.0)
            self.ln_x.bias.fill_(0.0)

    @staticmethod
    def _shift(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, N = self.n_head, self.head_size
        xx = self._shift(x) - x

        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w_raw = -F.softplus(-(self.w0 + torch.tanh(xw @ self.w1) @ self.w2)) - 0.5
        k = self.key(xk)
        v = self.value(xv)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = F.normalize((k * self.k_k).view(B, T, H, N), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * self.k_a)

        # Kernel ile ayni decay eslemesi; demo'nun saf torch dali
        # exp(-exp(w)) kullanir (bkz. wkv7_decay_demo).
        out, _ = wkv7_core(
            r.view(B, T, H, N),
            wkv7_decay(w_raw.view(B, T, H, N)),
            k.view(B, T, H, N),
            v.view(B, T, H, N),
            -kk.view(B, T, H, N),
            (kk * a).view(B, T, H, N),
        )
        out = self.ln_x(out.reshape(B * T, C)).view(B, T, C)
        out = out + (
            (r.view(B, T, H, N) * k.view(B, T, H, N) * self.r_k).sum(dim=-1, keepdim=True)
            * v.view(B, T, H, N)
        ).view(B, T, C)
        return self.output(out * g)
