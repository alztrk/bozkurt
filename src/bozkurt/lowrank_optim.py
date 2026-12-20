"""Dusuk dereceli / alt uzay optimizer'lari (arastirma harness'i icin).

GaLore (arXiv:2403.03507), ReLoRA (arXiv:2307.05695), APOLLO (arXiv:2412.05270)
ve LISA (arXiv:2404.05662) esinli dort uygulama. Hepsi ayni arayuzu izler:

    opt = GaLoreAdamW(model.parameters(), rank=8)
    opt.step()
    opt.state_dict() / opt.load_state_dict(...)   # torch.optim.Optimizer
    opt.state_bytes()                            # olculen (tensor) durum bayti
    opt.theoretical_state_bytes()                # sekil/ranktan analitik beklenti

Ortak kurallar:
- 2B parametreler (matrisler) alt uzay yolundan, 1B parametreler (norm /
  skaler) tam AdamW durumuyla guncellenir; ikisi de ayni `step()` icinde.
- `use_lowrank=False` verilen param grubu (orn. gomme / head) 2B olsa da tam
  AdamW ile guncellenir.
- Tum optimizer durumu fp32 tutulur (kucuk modellerde kararlilik icin).
- state_bytes() yalnizca optimizer durumundaki tensorleri sayar; model
  agirliklari ve gradyanlar sayilmaz. theoretical_state_bytes() ayni sayiyi
  parametre sekillerinden ve ranktan hesaplar; bir adim sonra ikisi esit
  olmalidir (tests/test_lowrank_optim.py bunu dogrular).
- `grad_centralize=True` (param grubu anahtari) verilirse adim oncesi
  bozkurt.optimizer.centralize_gradients_ uygulanir.

GPU gerekmez; tum kod CPU'da calisir.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from bozkurt.optimizer import centralize_gradients_

_FP32_BYTES = 4


# --- Kucuk yardimcilar ---------------------------------------------------------

def _is_matrix(p: Tensor) -> bool:
    """Dusuk dereceli yola uygun 2B parametre mi (1B'ler AdamW'ye duser)."""
    return p.ndim == 2 and min(p.shape) > 1


def _side_for(shape: tuple[int, int]) -> str:
    """Izdusum yonu: daha kisa kenara izdus et (state en kucuk olsun).

    G (m, n) icin m >= n ise sol (P: m x r, G_proj = P^T G: r x n),
    degilse sag (Q: n x r, G_proj = G Q: m x r).
    """
    return "left" if shape[0] >= shape[1] else "right"


def _proj_rank(shape: tuple[int, int], rank: int) -> int:
    return min(rank, min(shape))


def _latent_shape(shape: tuple[int, int], side: str, rank: int) -> tuple[int, int]:
    m, n = shape
    r = _proj_rank(shape, rank)
    return (r, n) if side == "left" else (m, r)


def _side_of(shape: tuple[int, int], proj: Tensor) -> str:
    """Izdusum yonunu projeksiyon matrisinin seklinden cikar.

    Yon state'te string olarak tutulmaz: torch.optim.Optimizer.load_state_dict
    string degerleri (Iterable olduklari icin) bozar.
    """
    return "left" if proj.shape[0] == shape[0] else "right"


def _project(grad: Tensor, proj: Tensor, side: str) -> Tensor:
    return proj.t() @ grad if side == "left" else grad @ proj


def _unproject(update: Tensor, proj: Tensor, side: str) -> Tensor:
    return proj @ update if side == "left" else update @ proj.t()


def _random_orthonormal(rows: int, rank: int, device) -> Tensor:
    """Rastgele ortogonal sutunlar (QR); APOLLO/LISA izdusumleri icin."""
    q, _ = torch.linalg.qr(torch.randn(rows, rank, device=device, dtype=torch.float32))
    return q


def _svd_subspace(grad: Tensor, rank: int) -> tuple[Tensor, str]:
    """Gradyanin en buyuk r tekil vektoru (GaLore alt uzayi)."""
    u, _s, vh = torch.linalg.svd(grad, full_matrices=False)
    side = _side_for(tuple(grad.shape))
    r = _proj_rank(tuple(grad.shape), rank)
    if side == "left":
        return u[:, :r].contiguous(), side
    return vh[:r, :].t().contiguous(), side


def _norm_scale(shape: tuple[int, int], rank: int, enabled: bool) -> float:
    """Alt uzay guncellemesini tam-rank Adam normuna esle (istege bagli).

    P ortogonal sutunlu oldugu icin ||P u|| = ||u||; u'nun r*min(m,n)
    koordinati ~1 iken tam uzay RMS'i sqrt(r/max(m,n)) kadar kucuktur.
    sqrt(max/r) ile carpinca guncelleme normu tam-rank AdamW ile ayni olur.
    Varsayilan kapali (GaLore kagidi bu olcegi uygulamaz; LR ile telafi eder).
    """
    if not enabled:
        return 1.0
    return math.sqrt(max(shape) / _proj_rank(shape, rank))


def _adam_moments(m: Tensor, v: Tensor, grad: Tensor,
                  b1: float, b2: float) -> None:
    m.mul_(b1).add_(grad, alpha=1.0 - b1)
    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)


def _bias_corrected(m: Tensor, v: Tensor, step: int,
                    b1: float, b2: float, eps: float) -> Tensor:
    m_hat = m / (1.0 - b1**step)
    v_hat = v / (1.0 - b2**step)
    return m_hat / (v_hat.sqrt() + eps)


# --- Ortak iskelet ------------------------------------------------------------

class LowRankOptimizer(torch.optim.Optimizer):
    """Ortak iskelet: bellek muhasebesi, tam AdamW yedegi, gradyan on isleme."""

    # --- bellek muhasebesi ---------------------------------------------------
    def state_bytes(self) -> int:
        """Optimizer durumundaki tensorlerin gercek bayt toplami.

        Python skalerleri (adim sayaclari) tensor degildir ve sayilmaz; her
        iki tarafta da ihmal edilebilir.
        """
        total = 0
        for state in self.state.values():
            for value in state.values():
                if torch.is_tensor(value):
                    total += value.numel() * value.element_size()
        return total

    def theoretical_state_bytes(self) -> int:
        """Sekil ve ranktan beklenen optimizer durum bayti (fp32).

        Bir adim atilmis her parametre icin gercek state_bytes() ile esit
        olmali; gradyan almamis parametreler gercek toplamda eksik kalir.
        """
        total = 0
        for group in self.param_groups:
            for p in group["params"]:
                if _is_matrix(p) and group.get("use_lowrank", True):
                    total += self._matrix_state_bytes(tuple(p.shape), group)
                else:
                    total += 2 * p.numel() * _FP32_BYTES
        return total

    def _matrix_state_bytes(self, shape: tuple[int, int], group: dict) -> int:
        raise NotImplementedError

    # --- ortak adim parcalari ------------------------------------------------
    def _maybe_centralize(self, group: dict) -> None:
        if group.get("grad_centralize", False):
            centralize_gradients_(group["params"])

    def _adamw_fallback(self, p: Tensor, group: dict) -> None:
        """Tam AdamW adimi: 1B parametreler ve use_lowrank=False gruplari."""
        state = self.state[p]
        if "step" not in state:
            state["step"] = 0
            state["m"] = torch.zeros_like(p, dtype=torch.float32)
            state["v"] = torch.zeros_like(p, dtype=torch.float32)
        state["step"] += 1
        t = state["step"]
        b1, b2 = group["betas"]
        lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
        grad = p.grad.float()
        m, v = state["m"], state["v"]
        _adam_moments(m, v, grad, b1, b2)
        update = _bias_corrected(m, v, t, b1, b2, eps)
        if wd:
            p.mul_(1.0 - lr * wd)
        p.add_(update, alpha=-lr)

    def _step_common(self, closure):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        return loss


# --- GaLore -------------------------------------------------------------------

class GaLoreAdamW(LowRankOptimizer):
    """GaLore (Zhao et al. 2024): gradyani SVD ile dusuk-rank alt uzaya indir.

    Her 2B parametre icin:
    - `update_proj_gap` adimda bir gradyanin (error feedback ile birikmis
      etkin gradyanin) en buyuk r tekil vektoru hesaplanir; izdusum matrisi
      P (veya Q) yenilenir.
    - Adam momentleri (m, v) yalnizca izdusum uzayinda (r x n veya m x r)
      tutulur; guncelleme P u (veya u Q^T) ile tam uzaya geri izdusurulur.
    - Error feedback acikken tam boyutlu artik gradyan `err = g_eff - P P^T
      g_eff` bir sonraki adima tasinir. `err` tam boyutludur ve state_bytes()
      icine dahildir; bellek kazanci bu yuzden kagittaki sinirsiz durumdan
      kucuktur (durustluk icin boyle).

    Alt uzay her yenilendiginde Adam momentleri sifirlanir ve yerel adim
    sayaci yeniden baslar (yeni tabanda eski momentler anlamsizdir).
    """

    def __init__(self, params, lr: float = 1e-3,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, rank: int = 8,
                 update_proj_gap: int = 200, error_feedback: bool = True,
                 subspace_norm: bool = False,
                 grad_centralize: bool = False) -> None:
        if rank < 1:
            raise ValueError(f"gecersiz rank: {rank}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        rank=rank, update_proj_gap=update_proj_gap,
                        error_feedback=error_feedback, subspace_norm=subspace_norm,
                        grad_centralize=grad_centralize)
        super().__init__(params, defaults)

    def _matrix_state_bytes(self, shape: tuple[int, int], group: dict) -> int:
        m, n = shape
        r = _proj_rank(shape, group["rank"])
        elems = max(m, n) * r + 2 * r * min(m, n)
        if group.get("error_feedback", True):
            elems += m * n
        return elems * _FP32_BYTES

    def _refresh(self, state: dict, grad: Tensor, group: dict) -> None:
        g_eff = grad + state["err"] if group["error_feedback"] else grad
        proj, side = _svd_subspace(g_eff, group["rank"])
        state["proj"] = proj
        state["m"] = torch.zeros(_latent_shape(tuple(grad.shape), side, group["rank"]),
                                 device=grad.device, dtype=torch.float32)
        state["v"] = torch.zeros_like(state["m"])
        state["t_adam"] = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = self._step_common(closure)
        for group in self.param_groups:
            self._maybe_centralize(group)
            b1, b2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            gap = group["update_proj_gap"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not _is_matrix(p) or not group.get("use_lowrank", True):
                    self._adamw_fallback(p, group)
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["proj"] = None
                    if group["error_feedback"]:
                        state["err"] = torch.zeros_like(grad)
                state["step"] += 1
                t = state["step"]
                if state["proj"] is None or (gap > 0 and (t - 1) % gap == 0):
                    self._refresh(state, grad, group)
                state["t_adam"] += 1
                g_eff = grad + state["err"] if group["error_feedback"] else grad
                proj = state["proj"]
                side = _side_of(tuple(p.shape), proj)
                g_proj = _project(g_eff, proj, side)
                m, v = state["m"], state["v"]
                _adam_moments(m, v, g_proj, b1, b2)
                update = _bias_corrected(m, v, state["t_adam"], b1, b2, eps)
                scale = _norm_scale(tuple(p.shape), group["rank"],
                                    group.get("subspace_norm", False))
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(_unproject(update, proj, side), alpha=-lr * scale)
                if group["error_feedback"]:
                    reconstructed = _unproject(_project(g_eff, proj, side), proj, side)
                    state["err"] = g_eff - reconstructed
        return loss


# --- ReLoRA -------------------------------------------------------------------

class ReLoRAAdamW(LowRankOptimizer):
    """ReLoRA (Lialin et al. 2023): dusuk-rank guncelleme + periyodik merge.

    Her 2B parametre W (m x n) icin A (r x n), B (m x r) faktorleri egitilir
    ve W = W_taban + B A gecerli agirlik olarak tutulur. Adam yalnizca A ve B
    uzerinde kosar; tam boyutlu bir moment tamponu YOKTUR (asil bellek
    kazanci budur). `merge_every` adimda bir B A guncellemesi agirliga
    islenir (merge) ve faktorler yeniden baslatilir (A rastgele, B = 0,
    Adam momentleri sifir). Faktor gradyanlari tam gradyandan:
    dL/dA = B^T G, dL/dB = G A^T.

    Not: taban agirligin ayri kopyasi tutulmaz; merge p += B A - B_eski
    A_eski farkiyla yerinde yapilir. Agirlik azaltma (weight decay) A/B'ye
    uygulanir, taban agirliga degil.
    """

    def __init__(self, params, lr: float = 1e-2,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, rank: int = 8,
                 merge_every: int = 100,
                 grad_centralize: bool = False) -> None:
        if rank < 1:
            raise ValueError(f"gecersiz rank: {rank}")
        if merge_every < 1:
            raise ValueError(f"gecersiz merge_every: {merge_every}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        rank=rank, merge_every=merge_every,
                        grad_centralize=grad_centralize)
        super().__init__(params, defaults)

    def _matrix_state_bytes(self, shape: tuple[int, int], group: dict) -> int:
        m, n = shape
        r = _proj_rank(shape, group["rank"])
        # A, B ve iki ser Adam momenti: 3 r m + 3 n r (fp32)
        return 3 * r * (m + n) * _FP32_BYTES

    @staticmethod
    def _fresh_a(rank: int, rows: int, device=None) -> Tensor:
        a = torch.empty(rank, rows, dtype=torch.float32, device=device)
        bound = 1.0 / rows**0.5
        return a.uniform_(-bound, bound)

    def _merge(self, state: dict, group: dict) -> None:
        n = state["A"].shape[1]
        r = state["A"].shape[0]
        state["A"] = self._fresh_a(r, n, state["A"].device)
        state["B"].zero_()
        state["m_A"].zero_()
        state["v_A"].zero_()
        state["m_B"].zero_()
        state["v_B"].zero_()
        state["t_adam"] = 0
        state["since_merge"] = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = self._step_common(closure)
        for group in self.param_groups:
            self._maybe_centralize(group)
            b1, b2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not _is_matrix(p) or not group.get("use_lowrank", True):
                    self._adamw_fallback(p, group)
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if "A" not in state:
                    m, n = p.shape
                    r = _proj_rank((m, n), group["rank"])
                    # W = W_taban + B A; A: (r, n), B: (m, r) -> B A: (m, n).
                    state["A"] = self._fresh_a(r, n, p.device)
                    state["B"] = torch.zeros(m, r, dtype=torch.float32, device=p.device)
                    state["m_A"] = torch.zeros(r, n, dtype=torch.float32, device=p.device)
                    state["v_A"] = torch.zeros(r, n, dtype=torch.float32, device=p.device)
                    state["m_B"] = torch.zeros(m, r, dtype=torch.float32, device=p.device)
                    state["v_B"] = torch.zeros(m, r, dtype=torch.float32, device=p.device)
                    state["t_adam"] = 0
                    state["since_merge"] = 0
                state["t_adam"] += 1
                t = state["t_adam"]
                A, B = state["A"], state["B"]
                old_delta = B @ A
                g_A = B.t() @ grad
                g_B = grad @ A.t()
                _adam_moments(state["m_A"], state["v_A"], g_A, b1, b2)
                _adam_moments(state["m_B"], state["v_B"], g_B, b1, b2)
                update_A = _bias_corrected(state["m_A"], state["v_A"], t, b1, b2, eps)
                update_B = _bias_corrected(state["m_B"], state["v_B"], t, b1, b2, eps)
                if wd:
                    A.mul_(1.0 - lr * wd)
                    B.mul_(1.0 - lr * wd)
                A.add_(update_A, alpha=-lr)
                B.add_(update_B, alpha=-lr)
                p.add_(B @ A - old_delta)
                state["since_merge"] += 1
                if state["since_merge"] >= group["merge_every"]:
                    self._merge(state, group)
        return loss


# --- APOLLO -------------------------------------------------------------------

class APOLLOAdamW(LowRankOptimizer):
    """APOLLO-Mini yaklasimi (Zhu et al. 2024) - basitlestirilmis uygulama.

    Orijinal APOLLO ikinci momenti kanal bazli / dusuk dereceli tahmin eder,
    izdusumu periyodik yeniler ve olcek duzeltmesini varyans tahmininden
    turetir. Bu uygulama APOLLO-Mini'nin ruhunu izler ama TAM MAKALE DEGILDIR:

    - Sabit rastgele ortogonal izdusum (QR), yenileme yok.
    - Adam momentleri (m, v) yalnizca izdusum uzayinda tutulur.
    - Olcek tahmini tek skaler: c_t = ort(g^2) / ort(v_proj); v_hat =
      v_proj * c_t. Boylece izdusum uzayindaki ikinci moment tam gradyanin
      ortalama karesine kalibre edilir (kanal bazli olcek yerine skaler).
    - Guncelleme izdusum uzayinda hesaplanip geri izdusurulur.
    """

    def __init__(self, params, lr: float = 1e-3,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, rank: int = 8,
                 subspace_norm: bool = False,
                 grad_centralize: bool = False) -> None:
        if rank < 1:
            raise ValueError(f"gecersiz rank: {rank}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        rank=rank, subspace_norm=subspace_norm,
                        grad_centralize=grad_centralize)
        super().__init__(params, defaults)

    def _matrix_state_bytes(self, shape: tuple[int, int], group: dict) -> int:
        m, n = shape
        r = _proj_rank(shape, group["rank"])
        return (max(m, n) * r + 2 * r * min(m, n)) * _FP32_BYTES

    @torch.no_grad()
    def step(self, closure=None):
        loss = self._step_common(closure)
        for group in self.param_groups:
            self._maybe_centralize(group)
            b1, b2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not _is_matrix(p) or not group.get("use_lowrank", True):
                    self._adamw_fallback(p, group)
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if "proj" not in state:
                    side = _side_for(tuple(p.shape))
                    rows = p.shape[0] if side == "left" else p.shape[1]
                    state["proj"] = _random_orthonormal(
                        rows, _proj_rank(tuple(p.shape), group["rank"]), p.device
                    )
                    latent = _latent_shape(tuple(p.shape), side, group["rank"])
                    state["m"] = torch.zeros(latent, dtype=torch.float32, device=p.device)
                    state["v"] = torch.zeros(latent, dtype=torch.float32, device=p.device)
                    state["step"] = 0
                state["step"] += 1
                t = state["step"]
                proj = state["proj"]
                side = _side_of(tuple(p.shape), proj)
                g_proj = _project(grad, proj, side)
                m, v = state["m"], state["v"]
                _adam_moments(m, v, g_proj, b1, b2)
                # Olcek tahmini: projeksiyon uzayindaki v'yi tam gradyanin
                # ortalama karesine kalibre et (izotropik varsayimda c ~ 1).
                v_scale = grad.square().mean() / v.mean().clamp_min(eps)
                v_hat = (v / (1.0 - b2**t)) * v_scale
                update = (m / (1.0 - b1**t)) / (v_hat.sqrt() + eps)
                scale = _norm_scale(tuple(p.shape), group["rank"],
                                    group.get("subspace_norm", False))
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(_unproject(update, proj, side), alpha=-lr * scale)
        return loss


# --- LISA ---------------------------------------------------------------------

class LISAAdamW(LowRankOptimizer):
    """LISA esinli secici AdamW (Pan et al. 2024) - basitlestirilmis uygulama.

    Orijinal LISA katman bazli onem orneklemesiyle her adimda yalnizca birkac
    katmani gunceller. Bu uygulama secimi koordinat duzeyine indirir ve
    rastgele alt uzayla birlestirir:

    - Her `update_proj_gap` adimda taze rastgele ortogonal alt uzay (r).
    - Izdusum edilmis gradyanda buyukluge gore top-k koordinat sabitlenir
      (k = keep_frac * r * min(m, n)).
    - Adam durumu yalnizca secilen koordinatlarda tutulur: m_sel, v_sel
      (k'lik vektorler) + indeksler. Bu yuzden state boyutu alt uzayin
      tamamindan da kucuktur.

    Guncelleme secilen koordinatlarda hesaplanip geri izdusurulur; secim
    disindaki koordinatlar o pencerede hic guncellenmez (LISA'nin seyrek
    guncelleme fikri).
    """

    def __init__(self, params, lr: float = 1e-3,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, rank: int = 8,
                 update_proj_gap: int = 100, keep_frac: float = 0.5,
                 subspace_norm: bool = False,
                 grad_centralize: bool = False) -> None:
        if rank < 1:
            raise ValueError(f"gecersiz rank: {rank}")
        if not 0.0 < keep_frac <= 1.0:
            raise ValueError(f"gecersiz keep_frac: {keep_frac}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        rank=rank, update_proj_gap=update_proj_gap,
                        keep_frac=keep_frac, subspace_norm=subspace_norm,
                        grad_centralize=grad_centralize)
        super().__init__(params, defaults)

    @staticmethod
    def _keep_count(shape: tuple[int, int], group: dict) -> int:
        r = _proj_rank(shape, group["rank"])
        latent = r * min(shape)
        return max(1, int(group["keep_frac"] * latent))

    def _matrix_state_bytes(self, shape: tuple[int, int], group: dict) -> int:
        m, n = shape
        r = _proj_rank(shape, group["rank"])
        k = self._keep_count(shape, group)
        # proj (fp32) + indeks (int64) + m_sel/v_sel (fp32)
        return max(m, n) * r * _FP32_BYTES + k * 8 + 2 * k * _FP32_BYTES

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        # torch, tum tensor state'lerini parametre dtype'ina (fp32) cevirir;
        # indeks tensoru int64 kalmali.
        for state in self.state.values():
            if "idx" in state and state["idx"].dtype != torch.int64:
                state["idx"] = state["idx"].long()

    @torch.no_grad()
    def step(self, closure=None):
        loss = self._step_common(closure)
        for group in self.param_groups:
            self._maybe_centralize(group)
            b1, b2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            gap = group["update_proj_gap"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if not _is_matrix(p) or not group.get("use_lowrank", True):
                    self._adamw_fallback(p, group)
                    continue
                grad = p.grad.float()
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["proj"] = None
                state["step"] += 1
                t = state["step"]
                if state["proj"] is None or (gap > 0 and (t - 1) % gap == 0):
                    side = _side_for(tuple(p.shape))
                    rows = p.shape[0] if side == "left" else p.shape[1]
                    proj = _random_orthonormal(
                        rows, _proj_rank(tuple(p.shape), group["rank"]), p.device
                    )
                    g_proj = _project(grad, proj, side)
                    k = self._keep_count(tuple(p.shape), group)
                    idx = torch.topk(g_proj.abs().flatten(), k).indices
                    state["proj"] = proj
                    state["idx"] = idx
                    state["m"] = torch.zeros(k, dtype=torch.float32, device=p.device)
                    state["v"] = torch.zeros(k, dtype=torch.float32, device=p.device)
                    state["t_adam"] = 0
                state["t_adam"] += 1
                proj, idx = state["proj"], state["idx"]
                side = _side_of(tuple(p.shape), proj)
                g_proj = _project(grad, proj, side).flatten()
                g_sel = g_proj.index_select(0, idx)
                m, v = state["m"], state["v"]
                _adam_moments(m, v, g_sel, b1, b2)
                update_sel = _bias_corrected(m, v, state["t_adam"], b1, b2, eps)
                update_flat = torch.zeros_like(g_proj)
                update_flat.index_copy_(0, idx, update_sel)
                update = update_flat.view(_latent_shape(tuple(p.shape), side, group["rank"]))
                scale = _norm_scale(tuple(p.shape), group["rank"],
                                    group.get("subspace_norm", False))
                if wd:
                    p.mul_(1.0 - lr * wd)
                p.add_(_unproject(update, proj, side), alpha=-lr * scale)
        return loss
