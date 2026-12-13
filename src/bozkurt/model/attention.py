"""Nedensel cok-baslikli oz-dikkat (v0.1: MHA, KV onbelleksiz).

QKV tek bir dogrusal katmanda uretilir (yanlilik yok). RoPE Q ve K'ya
uygulanir; V konumdan etkilenmez. Dikkat SDPA ile hesaplanir ve
is_causal=True her token'in yalnizca kendisini ve oncekileri gormesini saglar.
GQA (kv basligi azaltma) v0.4'te buraya eklenecek.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.rope import apply_rotary_embedding


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        batch, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).view(
            batch, seq_len, 3, self.n_heads, self.head_dim
        )
        query = qkv[:, :, 0].transpose(1, 2)
        key = qkv[:, :, 1].transpose(1, 2)
        value = qkv[:, :, 2].transpose(1, 2)
        query = apply_rotary_embedding(query, cosine, sine)
        key = apply_rotary_embedding(key, cosine, sine)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            dropout_p=0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return self.out_proj(attended)
