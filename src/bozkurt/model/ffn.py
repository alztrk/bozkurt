"""SwiGLU ileri beslemeli katman: down(silu(gate(x)) * up(x))."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.ternary import make_linear


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        ternary = config.ternary_weights
        scheme, ratio = config.quant_scheme, config.quant_ratio
        self.gate_proj = make_linear(ternary, config.d_model, config.ffn_dim, scheme, ratio)
        self.up_proj = make_linear(ternary, config.d_model, config.ffn_dim, scheme, ratio)
        self.down_proj = make_linear(ternary, config.ffn_dim, config.d_model, scheme, ratio)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
