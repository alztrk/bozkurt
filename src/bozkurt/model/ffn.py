"""SwiGLU ileri beslemeli katman: down(silu(gate(x)) * up(x))."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.norm import RMSNorm
from bozkurt.model.ternary import make_linear


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        ternary = config.ternary_weights
        scheme, ratio = config.quant_scheme, config.quant_ratio
        extra = dict(
            penalty=config.quant_penalty, debias=config.quant_debias,
            ema=config.quant_ema,
        )
        self.gate_proj = make_linear(ternary, config.d_model, config.ffn_dim, scheme, ratio, **extra)
        self.up_proj = make_linear(ternary, config.d_model, config.ffn_dim, scheme, ratio, **extra)
        self.down_proj = make_linear(ternary, config.ffn_dim, config.d_model, scheme, ratio, **extra)
        self.sub_norm = RMSNorm(config.d_model, config.norm_eps) if config.subln else None

    def forward(self, x: Tensor) -> Tensor:
        h = self.sub_norm(x) if self.sub_norm is not None else x
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
