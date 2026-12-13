"""Transformer blogu: on-norm dikkat + on-norm FFN, artik baglantili."""

from torch import Tensor, nn

from bozkurt.config import ModelConfig
from bozkurt.model.attention import KeyValue, SelfAttention
from bozkurt.model.ffn import SwiGLU
from bozkurt.model.norm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int = 0) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attention = SelfAttention(config, layer_index=layer_index)
        self.feed_forward_norm = RMSNorm(config.d_model, config.norm_eps)
        self.feed_forward = SwiGLU(config)
        self.attention_post_norm = (
            RMSNorm(config.d_model, config.norm_eps) if config.sandwich_norm else None
        )
        self.feed_forward_post_norm = (
            RMSNorm(config.d_model, config.norm_eps) if config.sandwich_norm else None
        )

    def forward(
        self,
        x: Tensor,
        past_key_value: KeyValue | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, KeyValue]:
        result = self.attention(
            self.attention_norm(x), past_key_value, use_cache=use_cache
        )
        if use_cache:
            attn_output, present = result
        else:
            attn_output, present = result, None
        x = x + attn_output
        if self.attention_post_norm is not None:
            x = self.attention_post_norm(x)
        x = x + self.feed_forward(self.feed_forward_norm(x))
        if self.feed_forward_post_norm is not None:
            x = self.feed_forward_post_norm(x)
        return (x, present) if use_cache else x
