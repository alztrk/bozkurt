"""Cok-token tahmini (MTP) basligi.

Her baslik, govdenin gizli durumundan gelecek token konumlarini tahmin eder.
Basliklar egitimde ek kayip olarak, cikarimda spekülatif taslak olarak
kullanilabilir. Varsayilan derinlik 0'dir (baslik yok); pilotlarda acilir.
"""

from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.norm import RMSNorm
from bozkurt.model.ternary import make_linear


class MTPHead(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.projection = make_linear(
            config.ternary_weights, config.d_model, config.d_model,
            config.quant_scheme, config.quant_ratio,
            penalty=config.quant_penalty, debias=config.quant_debias,
            ema=config.quant_ema, ewgs=config.quant_ewgs,
            learn_scale=config.quant_learn_scale,
            init_on_lattice=config.quant_init_lattice,
        )
        self.norm = RMSNorm(config.d_model, config.norm_eps)

    def forward(self, hidden: Tensor, embedding_weight: Tensor) -> Tensor:
        return F.linear(
            self.norm(hidden + self.projection(hidden)), embedding_weight
        )
