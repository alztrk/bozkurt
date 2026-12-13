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
    ) -> None:
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            momentum=momentum, beta2_muon=beta2_muon, use_muon=False,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["use_muon"]:
                self._muon_step(group, lr, wd)
            else:
                self._adamw_step(group, lr, wd)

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
            ortho = _ns5(buf)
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
