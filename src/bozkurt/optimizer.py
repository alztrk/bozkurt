"""Hibrit Muon/AdamW optimizer (NorMuon, arXiv:2510.05491 Algoritma 1).

2B matrisler Muon grubunda: momentum EMA -> NS5 ortogonalizasyon ->
satir-bazli ikinci moment normalizasyonu -> RMS-eslesmeli adim.
Diger parametreler (gomme/head/norm/skaler) AdamW grubunda.
"""

import torch
from torch import Tensor


def _ns5(x: Tensor) -> Tensor:
    """Klasik kuantum Newton-Schulz: tekill degerleri 1'e yakinsar (5 iter).

    Gram yonunu kucuk boyuta gore sec: satir<=sutun ise XX^T (sol),
    degilse X^TX (sag); tekill deger evrimi iki yonde de ayni kuantik.
    """
    x = x / (x.norm() + 1e-30)
    a, b, c = 3.4445, -4.7750, 2.0315
    if x.shape[0] <= x.shape[1]:
        for _ in range(5):
            aa = x @ x.t()
            x = a * x + (b * aa + c * (aa @ aa)) @ x
    else:
        for _ in range(5):
            aa = x.t() @ x
            x = a * x + x @ (b * aa + c * (aa @ aa))
    return x


# Relaxed cubic NS5 katsayilari (arXiv:2606.00371 Tablo, l0=7e-3, pik 1.3):
# her adim a_t*x + b_t*(x x^T) x; 5 adim x 2 matmul = 10 baskin matmul.
_CUBIC_NS_COEFFS = (
    (3.3656576, -3.3420992),
    (2.5744352, -1.4957376),
    (2.5368962, -1.4312570),
    (2.4418906, -1.2764040),
    (2.2230472, -0.9630650),
)


def _ns_cubic(x: Tensor) -> Tensor:
    """Relaxed cubic Newton-Schulz (5 adim): tekill degerler [0.7, 1.3] bandina."""
    x = x / (x.norm() + 1e-30)
    if x.shape[0] <= x.shape[1]:
        for a, b in _CUBIC_NS_COEFFS:
            x = a * x + b * ((x @ x.t()) @ x)
    else:
        for a, b in _CUBIC_NS_COEFFS:
            x = a * x + b * (x @ (x.t() @ x))
    return x


def _ns_batched(x: Tensor, mode: str) -> Tensor:
    """3B'lu (grup, m, n) toplu NS: ayni sekilli matrisler tek bmm zincirinde.

    Norm matris basina ayri hesaplanir (tekil durumda da aynisi).
    """
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-30)
    if mode == "cubic":
        if x.shape[-2] <= x.shape[-1]:
            for a, b in _CUBIC_NS_COEFFS:
                x = a * x + b * ((x @ x.transpose(-1, -2)) @ x)
        else:
            for a, b in _CUBIC_NS_COEFFS:
                x = a * x + b * (x @ (x.transpose(-1, -2) @ x))
    else:
        a, b, c = 3.4445, -4.7750, 2.0315
        if x.shape[-2] <= x.shape[-1]:
            for _ in range(5):
                aa = x @ x.transpose(-1, -2)
                x = a * x + (b * aa + c * (aa @ aa)) @ x
        else:
            for _ in range(5):
                aa = x.transpose(-1, -2) @ x
                x = a * x + x @ (b * aa + c * (aa @ aa))
    return x


class HybridMuonAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        param_groups,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        beta2_muon: float = 0.95,
        ns_mode: str = "quintic",
    ) -> None:
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            momentum=momentum, beta2_muon=beta2_muon, use_muon=False,
            ns_mode=ns_mode, batched_ns=False, adamw_foreach=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["use_muon"]:
                if group.get("batched_ns", False):
                    self._muon_step_batched(group, lr, wd)
                else:
                    self._muon_step(group, lr, wd)
            else:
                if group.get("adamw_foreach", False) and hasattr(torch, "_foreach_sqrt"):
                    self._adamw_step_foreach(group, lr, wd)
                else:
                    self._adamw_step(group, lr, wd)

    def _adamw_step_foreach(self, group, lr: float, wd: float) -> None:
        """Foreach AdamW: ayni durum formatiyla cok-tensorlu tek kernel serisi.

        Adim sayilari tum parametrelerde ayniysa (yogun egitimde oyle) bias
        duzeltmesi skaler kalir; farklilikta sirali yola dusulur.
        """
        b1, b2 = group["betas"]
        eps = group["eps"]
        params, grads, exp_avgs, exp_avg_sqs, counts = [], [], [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "step_count" not in state:
                state["step_count"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step_count"] += 1
            counts.append(state["step_count"])
            params.append(p)
            grads.append(p.grad)
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
        if not params:
            return
        if len(set(counts)) != 1:
            # Karma adim sayilari: sirali yol (durumlar zaten guncellendi,
            # sayaclari geri alip sirali adimi kosmak icin simdilik dogrudan
            # sirali formulle devam et).
            for p, grad, ea, eas, t in zip(params, grads, exp_avgs, exp_avg_sqs, counts):
                if wd != 0.0:
                    p.add_(p, alpha=-lr * wd)
                ea.mul_(b1).add_(grad, alpha=1.0 - b1)
                eas.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                denom = (eas.sqrt() / (b2**t) ** 0.5).add_(eps)
                p.addcdiv_(ea, denom, value=-lr / (1.0 - b1**t))
            return
        t = counts[0]
        if wd != 0.0:
            torch._foreach_add_(params, params, alpha=-lr * wd)
        torch._foreach_mul_(exp_avgs, b1)
        torch._foreach_add_(exp_avgs, grads, alpha=1.0 - b1)
        torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1.0 - b2)
        denoms = torch._foreach_sqrt(exp_avg_sqs)
        torch._foreach_div_(denoms, (1.0 - b2**t) ** 0.5)
        torch._foreach_add_(denoms, eps)
        updates = torch._foreach_div(exp_avgs, denoms)
        torch._foreach_mul_(updates, -lr / (1.0 - b1**t))
        torch._foreach_add_(params, updates)

    def _muon_step_batched(self, group, lr: float, wd: float) -> None:
        """Toplu NSli Muon adimi: momentum foreach, NS sekil-gruplu bmm."""
        beta1 = group["momentum"]
        beta2 = group["beta2_muon"]
        active, bufs, grads = [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "momentum_buf" not in state:
                state["momentum_buf"] = torch.zeros_like(p, dtype=torch.float32)
                state["row_v"] = torch.zeros(p.shape[0], device=p.device, dtype=torch.float32)
            active.append(p)
            bufs.append(state["momentum_buf"])
            grads.append(p.grad.float())
        if not active:
            return
        torch._foreach_mul_(bufs, beta1)
        torch._foreach_add_(bufs, grads, alpha=1.0 - beta1)
        mode = "cubic" if group.get("ns_mode") == "cubic" else "quintic"
        by_shape: dict[tuple, list[int]] = {}
        for i, p in enumerate(active):
            by_shape.setdefault(tuple(p.shape), []).append(i)
        # Sekil grubu basina uygula: stack/kopya tamponu grup bitince serbest
        # kalir (tepe ek VRAM = en buyuk grubun yigini, tum matrisler degil).
        for idxs in by_shape.values():
            if len(idxs) == 1:
                buf = bufs[idxs[0]]
                orthos = [_ns_cubic(buf) if mode == "cubic" else _ns5(buf)]
                ortho = None
            else:
                stacked = torch.stack([bufs[i] for i in idxs])
                ortho = _ns_batched(stacked, mode)
                orthos = [ortho[j] for j in range(len(idxs))]
                del stacked
            for ortho_i, i in zip(orthos, idxs):
                p = active[i]
                state = self.state[p]
                row_v = state["row_v"]
                row_v.mul_(beta2).add_(ortho_i.square().mean(dim=1), alpha=1.0 - beta2)
                scaled = ortho_i / (row_v.clamp(min=1e-10).sqrt() + 1e-8).unsqueeze(1)
                eta_hat = 0.2 * lr * (p.numel() ** 0.5) / (scaled.norm() + 1e-30)
                if wd != 0.0:
                    p.add_(p, alpha=-lr * wd)
                p.add_(scaled.to(p.dtype) * (-eta_hat).to(p.dtype))
            del ortho, orthos

    def _muon_step(self, group, lr: float, wd: float) -> None:
        beta1 = group["momentum"]
        beta2 = group["beta2_muon"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            grad = p.grad.float()
            if "momentum_buf" not in state:
                state["momentum_buf"] = torch.zeros_like(grad)
                state["row_v"] = torch.zeros(p.shape[0], device=p.device, dtype=torch.float32)
            buf = state["momentum_buf"]
            buf.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            ortho = _ns_cubic(buf) if group.get("ns_mode") == "cubic" else _ns5(buf)
            row_v = state["row_v"]
            row_v.mul_(beta2).add_(
                ortho.square().mean(dim=1), alpha=1.0 - beta2
            )
            scaled = ortho / (row_v.clamp(min=1e-10).sqrt() + 1e-8).unsqueeze(1)
            eta_hat = 0.2 * lr * (p.numel() ** 0.5) / (scaled.norm() + 1e-30)
            if wd != 0.0:
                p.add_(p, alpha=-lr * wd)
            # Tensor carpimi: float() senkronu yok.
            p.add_(scaled.to(p.dtype) * (-eta_hat).to(p.dtype))

    def _adamw_step(self, group, lr: float, wd: float) -> None:
        b1, b2 = group["betas"]
        eps = group["eps"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if "step_count" not in state:
                state["step_count"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step_count"] += 1
            t = state["step_count"]
            grad = p.grad
            if wd != 0.0:
                p.add_(p, alpha=-lr * wd)
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.mul_(b1).add_(grad, alpha=1.0 - b1)
            exp_avg_sq.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            bias1 = 1.0 - b1**t
            bias2 = 1.0 - b2**t
            denom = (exp_avg_sq.sqrt() / (bias2**0.5)).add_(eps)
            step_size = lr / bias1
            p.addcdiv_(exp_avg, denom, value=-step_size)
