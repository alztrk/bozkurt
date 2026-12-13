"""Transformer blogu: on-norm dikkat + on-norm FFN, artik baglantili."""

from torch import Tensor, nn

from bozkurt.config import ModelConfig
from bozkurt.model.attention import SelfAttention
from bozkurt.model.ffn import SwiGLU
from bozkurt.model.norm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int = 0) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attention = SelfAttention(config, layer_index=layer_index)
        self.feed_forward_norm = RMSNorm(config.d_model, config.norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.feed_forward_norm(x))
        return x
