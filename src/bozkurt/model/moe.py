"""Seyrek MoE FFN: top-k yonlendirmeli SwiGLU uzmanlari, kapasitesiz.

Dense SwiGLU ile ayni arayuz: ``forward(x)`` girdiyle ayni bicimde cikti doner;
boylece bir Transformer blogunda FFN yerine dogrudan kullanilabilir.

Tasarim:
- Router: ``Linear(d_model, n_experts, bias=False)`` + softmax.
- Her token icin en yuksek olasilikli ``top_k`` uzman secilir; cikti, secilen
  uzmanlarin SwiGLU ciktilarinin agirlikli toplamidir (top-1'de agirlik router
  olasiligi, top-k>1'de secilen agirliklar 1'e normalize edilir).
- Kapasite siniri / token damlamasi yoktur: her token sectigi uzmanlara gider.
- Opsiyonel paylasilan uzman(lar) her tokenda calisir (DeepSeekMoE tarzi).
- Yuk dengeleme yardimci kaybi (Switch formulu, top-k'ya genellestirilmis)
  ``last_aux_loss`` alaninda tutulur; egitim dongusu kendi katsayisiyla ekler.
  Boylece forward'in donusu dense SwiGLU ile ayni kalir.
- ``last_expert_counts`` her forward'da sifirlanip uzman basina atama sayisini
  tutar (yol kesme davranisini izlemek icin).
"""

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.ffn import SwiGLU
from bozkurt.model.norm import RMSNorm


class MoEFFN(nn.Module):
    """Top-k yonlendirmeli seyrek FFN; dense SwiGLU'nun yerine gecer."""

    def __init__(
        self,
        config: ModelConfig,
        n_experts: int = 4,
        top_k: int = 2,
        n_shared_experts: int = 0,
        aux_loss_coef: float = 0.01,
        expert_ffn_dim: int | None = None,
        renormalize: bool = True,
    ) -> None:
        super().__init__()
        if n_experts < 1:
            raise ValueError("n_experts en az 1 olmali")
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k [1, n_experts] araliginda olmali")
        if n_shared_experts < 0:
            raise ValueError("n_shared_experts negatif olamaz")
        if aux_loss_coef < 0.0:
            raise ValueError("aux_loss_coef negatif olmamali")
        self.config = config
        self.n_experts = n_experts
        self.top_k = top_k
        self.n_shared_experts = n_shared_experts
        self.aux_loss_coef = aux_loss_coef
        self.renormalize = renormalize
        self.expert_ffn_dim = config.ffn_dim if expert_ffn_dim is None else expert_ffn_dim
        if self.expert_ffn_dim < 1:
            raise ValueError("expert_ffn_dim pozitif olmali")
        # Alt-norm MoE girisine bir kez uygulanir; uzmanlar kendi normunu tasimaz.
        self.sub_norm = (
            RMSNorm(config.d_model, config.norm_eps) if config.subln else None
        )
        self.router = nn.Linear(config.d_model, n_experts, bias=False)
        expert_config = replace(config, ffn_dim=self.expert_ffn_dim, subln=False)
        self.experts = nn.ModuleList(
            SwiGLU(expert_config) for _ in range(n_experts)
        )
        self.shared_experts = nn.ModuleList(
            SwiGLU(expert_config) for _ in range(n_shared_experts)
        )
        # Dense SwiGLU ile ayni sekilde N(0, 0.02); artik izdusum olceklemesi
        # model duzeyinde (CausalTransformer._initialize_residual_projections)
        # yapilir, MoEFFN onu tekrarlamaz.
        for module in list(self.experts) + list(self.shared_experts):
            for linear in module.modules():
                if isinstance(linear, nn.Linear):
                    nn.init.normal_(linear.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.last_aux_loss: Tensor = torch.zeros(())
        self.last_expert_counts: Tensor = torch.zeros(n_experts, dtype=torch.long)

    # --- Parametre sayilari -------------------------------------------------

    @property
    def expert_parameter_count(self) -> int:
        """Tek yonlendirilmis uzmanin parametre sayisi."""
        return sum(parameter.numel() for parameter in self.experts[0].parameters())

    def total_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def active_parameter_count(self) -> int:
        """Token basina calisan parametre: router + norm + paylasilan + top_k uzman."""
        inactive = (self.n_experts - self.top_k) * self.expert_parameter_count
        return self.total_parameter_count() - inactive

    # --- Ileri gecis --------------------------------------------------------

    def forward(self, x: Tensor) -> Tensor:
        h = self.sub_norm(x) if self.sub_norm is not None else x
        shape = h.shape
        tokens = h.reshape(-1, shape[-1])
        router_logits = self.router(tokens)  # [T, E]
        probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_indices = probs.topk(self.top_k, dim=-1)  # [T, K]
        # top-1'de agirlik router olasiligi olarak kalir (Switch): boylece router
        # LM kaybinden de gradyan alir. top-k>1'de secilen agirliklar 1'e
        # normalize edilir (DeepSeek tarzi) cunku yalnizca goreli onem tasirlar.
        if self.renormalize and self.top_k > 1:
            weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        else:
            weights = topk_probs

        output = torch.zeros_like(tokens)
        for expert_index, expert in enumerate(self.experts):
            assigned = topk_indices == expert_index  # [T, K]
            if not bool(assigned.any()):
                continue
            token_ids, slots = assigned.nonzero(as_tuple=True)
            expert_out = expert(tokens[token_ids])
            output.index_add_(
                0, token_ids, expert_out * weights[token_ids, slots].unsqueeze(-1)
            )
        for shared in self.shared_experts:
            output = output + shared(tokens)

        # Switch yuk dengeleme kaybi: E * sum_i f_i * P_i.
        # f_i: atamalarin uzmana orani (top-k'da T*K uzerinden), P_i: ortalama
        # router olasiligi. Dengeli ve uniform yonlendirmede deger 1'dir.
        counts = torch.bincount(
            topk_indices.reshape(-1), minlength=self.n_experts
        ).to(probs.dtype)
        fraction = counts / counts.sum().clamp_min(1.0)
        self.last_aux_loss = self.n_experts * (fraction * probs.mean(dim=0)).sum()
        self.last_expert_counts = counts.detach().to(torch.long)

        return output.reshape(shape)
