"""Nedensel oz-dikkat (v0.4: GQA + yerel/global hibrit destegi).

Dikkat tipi config'den gelir:
- n_kv_heads < n_heads ise GQA: KV basliklari gruplarca paylasilir
  (tarihsel olarak repeat_interleave ile genisletilir; cekirdek duzeyi
  GQA daha sonra SDPA bayragiyla etkinlestirilebilir).
- attention_window_size tanimliysa yerel katmanlar yalnizca son pencereye bakar;
  global katmanlar (global_layer_interval) tam dikkati kullanir.
- Her katmanin RoPE tabani config.layer_rope_base(index) ile belirlenir
  (yerel: rope_base, global: global_rope_base varsa o).
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.norm import RMSNorm
from bozkurt.model.rope import RotaryEmbedding, apply_rotary_embedding


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, layer_index: int = 0) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.effective_n_kv_heads
        self.head_dim = config.head_dim
        self.window_size = config.layer_window_size(layer_index)
        self.rotary = RotaryEmbedding(
            config.head_dim, config.layer_rope_base(layer_index)
        )
        kv_dim = (config.n_heads + 2 * self.n_kv_heads) * config.head_dim
        self.qkv_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else None

    def forward(self, x: Tensor) -> Tensor:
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

        cosine, sine = self.rotary.cos_sin(seq_len, x.device, x.dtype)
        query = apply_rotary_embedding(query, cosine, sine)
        key = apply_rotary_embedding(key, cosine, sine)

        if self.n_kv_heads != self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            key = key.repeat_interleave(repeat, dim=1)
            value = value.repeat_interleave(repeat, dim=1)

        if self.window_size is None or seq_len <= 1:
            attended = F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=True
            )
        else:
            positions = torch.arange(seq_len, device=x.device)
            query_pos = positions.view(seq_len, 1)
            key_pos = positions.view(1, seq_len)
            allowed = (key_pos <= query_pos) & (
                key_pos >= query_pos - self.window_size + 1
            )
            attended = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=allowed.view(1, 1, seq_len, seq_len),
                dropout_p=0.0,
                is_causal=False,
            )
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.out_proj(attended)
