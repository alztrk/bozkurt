"""Transformer blogu: on-norm dikkat + on-norm FFN, artik baglantili."""

import torch
from torch import Tensor, nn

from bozkurt.config import ModelConfig
from bozkurt.model.attention import KeyValue, SelfAttention, StaticKVLayer
from bozkurt.model.ffn import SwiGLU
from bozkurt.model.norm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int = 0) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.norm_eps, fused=config.fused_rms_norm)
        self.attention = SelfAttention(config, layer_index=layer_index)
        self.feed_forward_norm = RMSNorm(config.d_model, config.norm_eps, fused=config.fused_rms_norm)
        self.feed_forward = SwiGLU(config)
        self.attention_post_norm = (
            RMSNorm(config.d_model, config.norm_eps, fused=config.fused_rms_norm)
            if config.sandwich_norm else None
        )
        self.feed_forward_post_norm = (
            RMSNorm(config.d_model, config.norm_eps, fused=config.fused_rms_norm)
            if config.sandwich_norm else None
        )
        self.use_checkpointing = config.gradient_checkpointing

    def _forward_impl(
        self,
        x: Tensor,
        past_key_value: KeyValue | None = None,
        absolute_offset: int = 0,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        attn_output = self.attention(
            self.attention_norm(x),
            past_key_value,
            absolute_offset=absolute_offset,
            use_cache=False,
            key_padding_mask=key_padding_mask,
        )
        if self.attention_post_norm is None:
            # Residual toplama ile FFN on-normu tek geçişte birleşebilir.
            x, normed = self.feed_forward_norm.forward_residual(x, attn_output)
        else:
            x = x + attn_output
            x = self.attention_post_norm(x)
            normed = self.feed_forward_norm(x)
        x = x + self.feed_forward(normed)
        if self.feed_forward_post_norm is not None:
            x = self.feed_forward_post_norm(x)
        return x

    def forward(
        self,
        x: Tensor,
        past_key_value: KeyValue | None = None,
        absolute_offset: int = 0,
        use_cache: bool = False,
        static_layer: StaticKVLayer | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KeyValue | None]:
        if use_cache or static_layer is not None:
            result = self.attention(
                self.attention_norm(x),
                past_key_value,
                absolute_offset=absolute_offset,
                use_cache=use_cache,
                static_layer=static_layer,
            )
            attn_output, present = result
            if self.attention_post_norm is None:
                x, normed = self.feed_forward_norm.forward_residual(x, attn_output)
            else:
                x = x + attn_output
                x = self.attention_post_norm(x)
                normed = self.feed_forward_norm(x)
            x = x + self.feed_forward(normed)
            if self.feed_forward_post_norm is not None:
                x = self.feed_forward_post_norm(x)
            return x, present
        if (
            self.use_checkpointing
            and self.training
            and torch.is_grad_enabled()
            and past_key_value is None
            and key_padding_mask is None
            and absolute_offset == 0
        ):
            return torch.utils.checkpoint.checkpoint(
                self._forward_impl, x, use_reentrant=False
            )
        return self._forward_impl(x, past_key_value, absolute_offset, key_padding_mask)
