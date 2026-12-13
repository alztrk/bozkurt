"""Nedensel oz-dikkat (v0.4: GQA + hibrit; v0.2: KV onbellegi).

KV onbellegi tasarimi:
- Saklanan K/V, GQA'da genisletilmemis (n_kv) bicimdedir; baslik cogaltma
  yalnizca dikkat hesabi sirasinda yapilir. Bellek kazanci buradan gelir.
- Yeni parca RoPE ile doner, sonra gecmisle birlestirilir (gecmis zaten donmus).
- use_cache=False ise cikti tek tensor; True ise (cikti, (K, V)) dondurulur.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.norm import RMSNorm
from bozkurt.model.rope import RotaryEmbedding, apply_rotary_embedding

KeyValue = tuple[Tensor, Tensor]


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int = 0) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.effective_n_kv_heads
        self.head_dim = config.head_dim
        self.window_size = config.layer_window_size(layer_index)
        self.rotary = RotaryEmbedding(
            config.head_dim,
            config.layer_rope_base(layer_index),
            scaling_factor=config.rope_scaling_factor,
            original_max_seq_len=config.original_max_seq_len,
            beta_fast=config.yarn_beta_fast,
            beta_slow=config.yarn_beta_slow,
        )
        kv_dim = (config.n_heads + 2 * self.n_kv_heads) * config.head_dim
        self.qkv_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else None

    def forward(
        self,
        x: Tensor,
        past_key_value: KeyValue | None = None,
        use_cache: bool = False,
    ) -> Tensor | tuple[Tensor, KeyValue]:
        batch, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).view(
            batch, seq_len, self.n_heads + 2 * self.n_kv_heads, self.head_dim
        )
        query = qkv[:, :, : self.n_heads].transpose(1, 2)
        key = qkv[:, :, self.n_heads : self.n_heads + self.n_kv_heads].transpose(1, 2)
        value = qkv[:, :, self.n_heads + self.n_kv_heads :].transpose(1, 2)

        if self.q_norm is not None:
            query = self.q_norm(query)
            key = self.k_norm(key)

        past_len = 0 if past_key_value is None else past_key_value[0].shape[2]
        cosine, sine = self.rotary.cos_sin(
            seq_len, x.device, x.dtype, position_offset=past_len
        )
        query = apply_rotary_embedding(query, cosine, sine)
        key = apply_rotary_embedding(key, cosine, sine)

        if past_key_value is not None:
            key = torch.cat((past_key_value[0], key), dim=2)
            value = torch.cat((past_key_value[1], value), dim=2)
        present = (key, value) if use_cache else None

        if self.n_kv_heads != self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            key = key.repeat_interleave(repeat, dim=1)
            value = value.repeat_interleave(repeat, dim=1)

        attended = self._attend(query, key, value, past_len)
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.out_proj(attended)
        return (output, present) if use_cache else output

    def _attend(
        self, query: Tensor, key: Tensor, value: Tensor, past_len: int
    ) -> Tensor:
        seq_len = query.shape[2]
        total_len = key.shape[2]
        if self.window_size is None and past_len == 0:
            return F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=True
            )
        if self.window_size is None and seq_len == 1:
            return F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=False
            )
        positions = torch.arange(total_len, device=query.device)
        query_pos = (past_len + torch.arange(seq_len, device=query.device)).view(-1, 1)
        allowed = positions.view(1, -1) <= query_pos
        if self.window_size is not None:
            allowed = allowed & (positions.view(1, -1) >= query_pos - self.window_size + 1)
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=allowed.view(1, 1, seq_len, total_len),
            dropout_p=0.0,
            is_causal=False,
        )
