"""SwiGLU FFN: down(silu(gate(x)) * up(x)), gate+up tek fused GEMM'de."""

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
            ema=config.quant_ema, ewgs=config.quant_ewgs,
            learn_scale=config.quant_learn_scale,
            init_on_lattice=config.quant_init_lattice,
        )
        self.ffn_dim = config.ffn_dim
        self.gate_up_proj = make_linear(
            ternary, config.d_model, 2 * config.ffn_dim, scheme, ratio, **extra
        )
        self.down_proj = make_linear(ternary, config.ffn_dim, config.d_model, scheme, ratio, **extra)
        self.sub_norm = RMSNorm(config.d_model, config.norm_eps) if config.subln else None

    def forward(self, x: Tensor) -> Tensor:
        h = self.sub_norm(x) if self.sub_norm is not None else x
        gate, up = self.gate_up_proj(h).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs) -> None:
        # Eski checkpoint uyumlulugu: ayri gate_proj/up_proj agirliklarini birlestir.
        gate_key = f"{prefix}gate_proj.weight"
        up_key = f"{prefix}up_proj.weight"
        fused_key = f"{prefix}gate_up_proj.weight"
        if gate_key in state_dict and up_key in state_dict and fused_key not in state_dict:
            state_dict[fused_key] = torch.cat(
                [state_dict.pop(gate_key), state_dict.pop(up_key)], dim=0
            )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )
