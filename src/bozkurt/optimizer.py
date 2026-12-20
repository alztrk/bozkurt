"""Hibrit Muon/AdamW optimizer (NorMuon, arXiv:2510.05491 Algoritma 1).

2B matrisler Muon grubunda: momentum EMA -> NS5 ortogonalizasyon ->
satir-bazli ikinci moment normalizasyonu -> RMS-eslesmeli adim.
Diger parametreler (gomme/head/norm/skaler) AdamW grubunda.

Muon/NorMuon NS butcesi `ns_steps` ile secilir; 3 ve 5 adim varyantlari
desteklenir (varsayilan 5).
"""

import torch
from torch import Tensor


def _ns5(x: Tensor, steps: int = 5) -> Tensor:
    """Klasik kuantum Newton-Schulz: tekill degerleri 1'e yakinsar.

    Gram yonunu kucuk boyuta gore sec: satir<=sutun ise XX^T (sol),
    degilse X^TX (sag); tekill deger evrimi iki yonde de ayni kuantik.
    `steps` NS butcesidir (varsayilan 5); az adim daha ucuz, daha kaba
    ortogonalizasyon verir.
    """
    x = x / (x.norm() + 1e-30)
    a, b, c = 3.4445, -4.7750, 2.0315
    if x.shape[0] <= x.shape[1]:
        for _ in range(steps):
            aa = x @ x.t()
            x = a * x + (b * aa + c * (aa @ aa)) @ x
    else:
        for _ in range(steps):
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


def _ns_cubic(x: Tensor, steps: int = 5) -> Tensor:
    """Relaxed cubic Newton-Schulz: tekill degerler [0.7, 1.3] bandina.

    `steps` ilk NS iterasyonlarinin sayisidir (varsayilan 5 = tam tablo).
    """
    x = x / (x.norm() + 1e-30)
    if x.shape[0] <= x.shape[1]:
        for a, b in _CUBIC_NS_COEFFS[:steps]:
            x = a * x + b * ((x @ x.t()) @ x)
    else:
        for a, b in _CUBIC_NS_COEFFS[:steps]:
            x = a * x + b * (x @ (x.t() @ x))
    return x


def _ns_batched(x: Tensor, mode: str, steps: int = 5) -> Tensor:
    """3B'lu (grup, m, n) toplu NS: ayni sekilli matrisler tek bmm zincirinde.

    Norm matris basina ayri hesaplanir (tekil durumda da aynisi).
    """
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-30)
    if mode == "cubic":
        if x.shape[-2] <= x.shape[-1]:
            for a, b in _CUBIC_NS_COEFFS[:steps]:
                x = a * x + b * ((x @ x.transpose(-1, -2)) @ x)
        else:
            for a, b in _CUBIC_NS_COEFFS[:steps]:
                x = a * x + b * (x @ (x.transpose(-1, -2) @ x))
    else:
        a, b, c = 3.4445, -4.7750, 2.0315
        if x.shape[-2] <= x.shape[-1]:
            for _ in range(steps):
                aa = x @ x.transpose(-1, -2)
                x = a * x + (b * aa + c * (aa @ aa)) @ x
        else:
            for _ in range(steps):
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
        row_norm: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            momentum=momentum, beta2_muon=beta2_muon, use_muon=False,
            ns_mode=ns_mode, batched_ns=False, adamw_foreach=False,
            row_norm=row_norm, ns_steps=ns_steps,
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
        ns_steps = int(group.get("ns_steps", 5))
        by_shape: dict[tuple, list[int]] = {}
        for i, p in enumerate(active):
            by_shape.setdefault(tuple(p.shape), []).append(i)
        # Sekil grubu basina uygula: stack/kopya tamponu grup bitince serbest
        # kalir (tepe ek VRAM = en buyuk grubun yigini, tum matrisler degil).
        for idxs in by_shape.values():
            if len(idxs) == 1:
                buf = bufs[idxs[0]]
                orthos = [_ns_cubic(buf, ns_steps) if mode == "cubic"
                          else _ns5(buf, ns_steps)]
                ortho = None
            else:
                stacked = torch.stack([bufs[i] for i in idxs])
                ortho = _ns_batched(stacked, mode, ns_steps)
                orthos = [ortho[j] for j in range(len(idxs))]
                del stacked
            for ortho_i, i in zip(orthos, idxs):
                p = active[i]
                state = self.state[p]
                if group.get("row_norm", True):
                    row_v = state["row_v"]
                    row_v.mul_(beta2).add_(ortho_i.square().mean(dim=1), alpha=1.0 - beta2)
                    scaled = ortho_i / (row_v.clamp(min=1e-10).sqrt() + 1e-8).unsqueeze(1)
                else:
                    scaled = ortho_i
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
            ns_steps = int(group.get("ns_steps", 5))
            ortho = (_ns_cubic(buf, ns_steps) if group.get("ns_mode") == "cubic"
                     else _ns5(buf, ns_steps))
            if group.get("row_norm", True):
                row_v = state["row_v"]
                row_v.mul_(beta2).add_(
                    ortho.square().mean(dim=1), alpha=1.0 - beta2
                )
                scaled = ortho / (row_v.clamp(min=1e-10).sqrt() + 1e-8).unsqueeze(1)
            else:
                scaled = ortho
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


# --- Ogrenme verimliligi adaylari (arastirma harness'i icin) -------------------
#
# Hepsi ayni arayuzu izler: torch.optim.Optimizer, elle yazilmis state, foreach
# yok. Kucuk modellerde karsilastirmali pilot icin tasarlandi; uretim yolu
# HybridMuonAdamW olmaya devam eder.


def centralize_gradients_(parameters) -> None:
    """Gradient centralization (Yong et al. 2020): 2B+ gradyanda satir ortasini cikar.

    Yerinde uygulanir; adim oncesi cagrilir. 1B (norm/skaler) parametrelere
    dokunmaz.
    """
    for p in parameters:
        if p.grad is None or p.grad.ndim < 2:
            continue
        dims = tuple(range(1, p.grad.ndim))
        p.grad.sub_(p.grad.mean(dim=dims, keepdim=True))


def adaptive_gradient_clipping_(parameters, clip: float = 0.01,
                                eps: float = 1e-3) -> None:
    """Adaptive gradient clipping (Brock et al. 2021): birim normu parametreye bagla.

    Her 2B+ tensorde satir bazli gradyan normu, `clip * max(|p|, eps)` ile
    sinirlanir. Global clip_grad_norm_ sonrasi uygulanirsa ikinci bir koruma
    katmani olur.
    """
    for p in parameters:
        if p.grad is None or p.grad.ndim < 2:
            continue
        dims = tuple(range(1, p.grad.ndim))
        param_norm = p.detach().norm(dim=dims, keepdim=True).clamp_min(eps)
        grad_norm = p.grad.norm(dim=dims, keepdim=True).clamp_min(1e-6)
        max_norm = clip * param_norm
        p.grad.mul_(torch.clamp(max_norm / grad_norm, max=1.0))


class Lion(torch.optim.Optimizer):
    """Lion (Chen et al. 2023): isaretli momentum guncellemesi, tek state.

    p <- p - lr * (sign(b1*m + (1-b1)*g) + wd*p)
    m <- b2*m + (1-b2)*g
    AdamW'nin iki state'ine karsi bellek yarisi; lr tipik olarak AdamW'nin
    ~1/3-1/10'u kadardir.
    """

    def __init__(self, params, lr: float = 1e-4,
                 betas: tuple[float, float] = (0.9, 0.99),
                 weight_decay: float = 0.0) -> None:
        if lr < 0.0:
            raise ValueError(f"gecersiz lr: {lr}")
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr = group["lr"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(p)
                m = state["exp_avg"]
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                update = torch.lerp(grad, m, b1).sign_()
                m.mul_(b2).add_(grad, alpha=1.0 - b2)
                p.add_(update, alpha=-lr)
        return loss


class CautiousAdamW(torch.optim.Optimizer):
    """Cautious AdamW (Liang et al. 2024): yalnizca gradyanla ayni yonde guncelle.

    AdamW'nin isaretli guncellemesi, `exp_avg * grad <= 0` olan koordinatlarda
    sifirlanir. Ek state yok; ikinci momentum zaten yonu tasir.
    """

    def __init__(self, params, lr: float = 3e-4,
                 betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.01) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "step_count" not in state:
                    state["step_count"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step_count"] += 1
                t = state["step_count"]
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.mul_(b1).add_(grad, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                denom = (v.sqrt() / (1.0 - b2**t) ** 0.5).add_(eps)
                mask = (m * grad > 0).to(p.dtype)
                p.addcdiv_(m * mask, denom, value=-lr / (1.0 - b1**t))
        return loss


class Adafactor(torch.optim.Optimizer):
    """Adafactor (Shazeer & Stern 2018): faktore ayrilmis ikinci moment.

    2B tensorlerde satir/sutun ortalamalari tutulur (state ~ (m+n) scaler),
    v ~ dis carpim / ortalama. relative_step acikken adim olcegi
    lr * max(eps2, RMS(p)) olur. Bellek sinirli pilotlarin standart adayi.
    """

    def __init__(self, params, lr: float = 1e-3, beta2: float = 0.999,
                 eps: tuple[float, float] = (1e-30, 1e-3),
                 weight_decay: float = 0.0,
                 relative_step: bool = True) -> None:
        defaults = dict(lr=lr, beta2=beta2, eps=eps, weight_decay=weight_decay,
                        relative_step=relative_step)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b2 = group["beta2"]
            eps1, eps2 = group["eps"]
            wd = group["weight_decay"]
            base_lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                factored = grad.ndim >= 2
                if factored:
                    rows, cols = grad.shape[0], grad.shape[1]
                    if "row" not in state:
                        state["row"] = torch.zeros(rows, device=p.device)
                        state["col"] = torch.zeros(cols, device=p.device)
                    row, col = state["row"], state["col"]
                    row.mul_(b2).add_(grad.square().mean(dim=1), alpha=1.0 - b2)
                    col.mul_(b2).add_(grad.square().mean(dim=0), alpha=1.0 - b2)
                    approx = row.unsqueeze(1) @ col.unsqueeze(0) / row.mean().clamp_min(eps1)
                    denom = approx.sqrt().add_(eps1)
                else:
                    if "exp_avg_sq" not in state:
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    v = state["exp_avg_sq"]
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    denom = v.sqrt().add_(eps1)
                lr = base_lr
                if group["relative_step"]:
                    lr = base_lr * max(float(p.detach().pow(2).mean().sqrt()), eps2)
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.addcdiv_(grad, denom, value=-lr)
        return loss


class AdEMAMix(torch.optim.Optimizer):
    """AdEMAMix (Pagliardini et al. 2024): hizli + cok yavas momentum.

    m1 (b1, kisa), m2 (b3, cok uzun), v (b2). Guncelleme
    (m1 + alpha*m2) / sqrt(v). alpha ve b3 egitim boyunca artirilabilir;
    bu uygulama sabit deger alir (kisa pilotlarda rampa anlamsiz).
    """

    def __init__(self, params, lr: float = 3e-4,
                 betas: tuple[float, float, float] = (0.9, 0.999, 0.9999),
                 alpha: float = 1.0, eps: float = 1e-8,
                 weight_decay: float = 0.01) -> None:
        defaults = dict(lr=lr, betas=betas, alpha=alpha, eps=eps,
                        weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2, b3 = group["betas"]
            lr, eps, wd, alpha = group["lr"], group["eps"], group["weight_decay"], group["alpha"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "step_count" not in state:
                    state["step_count"] = 0
                    state["m1"] = torch.zeros_like(p)
                    state["m2"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step_count"] += 1
                t = state["step_count"]
                m1, m2, v = state["m1"], state["m2"], state["v"]
                m1.mul_(b1).add_(grad, alpha=1.0 - b1)
                m2.mul_(b3).add_(grad, alpha=1.0 - b3)
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                denom = (v.sqrt() / (1.0 - b2**t) ** 0.5).add_(eps)
                update = (m1 / (1.0 - b1**t)) + alpha * (m2 / (1.0 - b3**t))
                p.addcdiv_(update, denom, value=-lr)
        return loss


class ScheduleFreeAdamW(torch.optim.Optimizer):
    """Schedule-Free AdamW (Defazio et al. 2024), yerel uygulama.

    Iki yineleme tutulur: z (taban) ve x (agirlik ortalamasi). Ileri/geri
    gecis y = (1-b1)*z + b1*x noktasinda yapilir; adimdan sonra
    x <- (1-c)*x + c*z (c = 1/(t+1)). Egitim oncesi `train()`, dogrulama
    oncesi `eval()` cagrilmalidir; `eval()` parametreleri x'e kopyalar.
    """

    def __init__(self, params, lr: float = 1e-3,
                 betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self._training_mode = True

    def _ensure_state(self, p) -> dict:
        state = self.state[p]
        if "z" not in state:
            state["z"] = p.detach().clone()
            state["x"] = p.detach().clone()
            state["v"] = torch.zeros_like(p)
            state["step_count"] = 0
        return state

    def train(self) -> None:
        """Parametreleri y = (1-b1)*z + b1*x noktasina getir (ileri gecis icin)."""
        for group in self.param_groups:
            b1 = group["betas"][0]
            for p in group["params"]:
                state = self._ensure_state(p)
                p.detach().lerp_(state["z"], 1.0 - b1)
        self._training_mode = True

    def eval(self) -> None:
        """Parametreleri ortalamaya (x) kopyala (dogrulama/cikarim icin)."""
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "x" in state:
                    p.detach().copy_(state["x"])
        self._training_mode = False

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self._ensure_state(p)
                state["step_count"] += 1
                t = state["step_count"]
                z, x, v = state["z"], state["x"], state["v"]
                v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                denom = (v.sqrt() / (1.0 - b2**t) ** 0.5).add_(eps)
                if wd != 0.0:
                    z.mul_(1.0 - lr * wd)
                z.addcdiv_(grad, denom, value=-lr)
                c = 1.0 / (t + 1)
                x.lerp_(z, c)
                p.detach().copy_(x)
        return loss


class SCALE(torch.optim.Optimizer):
    """SCALE: Stochastic Column-normAlized Last-layer momEntum (Glentis et al. 2026).

    Resmi kaynak: Glentis, Li, Han, Hong, "Memory-Efficient LLM Pretraining via
    Minimalist Optimizer Design", ICML 2026, PMLR 306:35197-35226,
    https://proceedings.mlr.press/v306/glentis26a.html. Resmi uygulama:
    https://github.com/OptimAI-Lab/Minimalist_LLM_Pretraining
    (mem_eff_pt/pt_scale/scale_optimizer.py).

    Semantik (Algorithm 1):
    - "main" 2B parametreler: u = g / sqrt(mean(g^2, dim=col_dim)); p -= lr*u
      (momentum yok). Sutun-yonlu normalizasyon cikti boyutu boyunca yapilir
      (col_dim=1); gomme katmaninda resmi kodda col_dim=0 (sozluk boyunca).
    - "secondary" 2B parametreler (son katman/cikti basligi): ayni normalizasyon,
      ama g yerine birinci moment tamponu kullanilir:
      m <- lerp(m, g, 1-momentum); u = m / sqrt(mean(m^2, dim=col_dim)).
    - "oned" 1B parametreler (norm/bias/skaler): AdamW (beta1, beta2, eps).
    - Ayrik weight decay: p *= (1 - lr*wd) (guncellemeden once).
    - 1B AdamW ogrenme hizi resmi koddaki gibi adam_lr/max_lr oraniyla olceklenir
      (adam_lr verilmezse oran 1).

    Roller grup anahtarlariyla acik verilir (`role`: main/secondary/oned,
    `col_dim`); resmi kodda bunlar parametre adina bakilarak secilir.

    Sadelestirmeler/uyarlamalar:
    - Resmi koddaki "embed_tokens" ad kontrolu yerine `col_dim=0` grup anahtari
      kullanilir; bozkurt'ta gomme ve cikti basligi tied oldugu icin resmi
      gruplama gomneyi "main" sayar ve ayri bir son-katman momentumu olusmaz
      (bagimsiz head varsa "secondary" grubuna konur).
    - >2B gradyan resmi koddaki gibi (cikti, kalan) seklinde duzlestirilir.
    - Resmi koddaki p.data yerinde guncellemeleri torch no_grad altinda
      p.mul_/p.add_ ile yapilir; sayisal semantik aynidir.
    """

    def __init__(
        self,
        param_groups,
        lr: float = 1e-3,
        momentum: float = 0.9,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        adam_lr: float | None = None,
    ) -> None:
        self._max_lr = float(lr)
        if adam_lr is None:
            adam_lr = lr
        defaults = dict(
            lr=lr, momentum=momentum, betas=betas, eps=eps,
            weight_decay=weight_decay, adam_lr=adam_lr,
            role="main", col_dim=1,
        )
        super().__init__(param_groups, defaults)

    def _matrix_step(self, p, group, lr: float, wd: float) -> None:
        g = p.grad
        if g is None:
            return
        if g.ndim < 2:
            raise ValueError("SCALE: 1B parametre 'oned' grubunda olmali")
        if g.ndim > 2:
            g = g.reshape(g.shape[0], -1)
            target = p.view(p.shape[0], -1)
        else:
            target = p
        if group.get("role", "main") == "secondary":
            state = self.state[p]
            if "moment1" not in state:
                state["moment1"] = torch.zeros_like(g)
            buf = state["moment1"]
            buf.lerp_(g, 1.0 - group["momentum"])
            g = buf
        col_dim = int(group.get("col_dim", 1))
        scale = g.square().mean(dim=col_dim, keepdim=True).sqrt().clamp_min_(1e-8)
        update = g / scale
        if wd != 0.0:
            target.mul_(1.0 - lr * wd)
        target.add_(update, alpha=-lr)

    def _oned_step(self, p, group, lr: float, wd: float) -> None:
        g = p.grad
        if g is None:
            return
        state = self.state[p]
        if "step" not in state:
            state["step"] = 0
            state["moment1"] = torch.zeros_like(g)
            state["moment2"] = torch.zeros_like(g)
        state["step"] += 1
        t = state["step"]
        b1, b2 = group["betas"]
        m, v = state["moment1"], state["moment2"]
        m.lerp_(g, 1.0 - b1)
        v.lerp_(g.square(), 1.0 - b2)
        update = m / (group["eps"] + v.sqrt())
        correction = (1.0 - b1**t) / (1.0 - b2**t) ** 0.5
        if wd != 0.0:
            p.mul_(1.0 - lr * wd)
        p.add_(update, alpha=-lr / correction)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            role = group.get("role", "main")
            if role == "oned":
                adam_lr = group.get("adam_lr", lr)
                oned_lr = lr * (adam_lr / self._max_lr) if self._max_lr else lr
                for p in group["params"]:
                    self._oned_step(p, group, oned_lr, wd)
            elif role in ("main", "secondary"):
                for p in group["params"]:
                    self._matrix_step(p, group, lr, wd)
            else:
                raise ValueError(f"SCALE: bilinmeyen rol {role!r}")
        return loss
