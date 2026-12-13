"""Nedensel oz-dikkat (v0.4: GQA + hibrit; v0.2: KV onbellegi).

KV onbellegi tasarimi:
- Saklanan K/V, GQA'da genisletilmemis (n_kv) bicimdedir; SDPA baslik
  cogaltmasini cekirdek icinde (enable_gqa) yapar, genisletilmis kopya
  bellekte olusmaz. Bellek kazanci buradan gelir.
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
        self.rope_dim = config.layer_rope_dim(layer_index)
        self.rotary = (
            RotaryEmbedding(
                self.rope_dim,
                config.layer_rope_base(layer_index),
                scaling_factor=config.rope_scaling_factor,
                original_max_seq_len=config.original_max_seq_len,
                beta_fast=config.yarn_beta_fast,
                beta_slow=config.yarn_beta_slow,
            )
            if self.rope_dim > 0
            else None
        )
        kv_dim = (config.n_heads + 2 * self.n_kv_heads) * config.head_dim
        self.qkv_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else None
        self.gate_proj = (
            nn.Linear(config.d_model, config.n_heads, bias=False)
            if config.gated_attention
            else None
        )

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
        if self.rotary is not None:
            cosine, sine = self.rotary.cos_sin(
                seq_len, x.device, x.dtype, position_offset=past_len
            )
            query = torch.cat(
                (
                    apply_rotary_embedding(query[..., : self.rope_dim], cosine, sine),
                    query[..., self.rope_dim :],
                ),
                dim=-1,
            )
            key = torch.cat(
                (
                    apply_rotary_embedding(key[..., : self.rope_dim], cosine, sine),
                    key[..., self.rope_dim :],
                ),
                dim=-1,
            )

        if past_key_value is not None:
            key = torch.cat((past_key_value[0], key), dim=2)
            value = torch.cat((past_key_value[1], value), dim=2)
        present = (key, value) if use_cache else None

        attended = self._attend(query, key, value, past_len)
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
            attended = attended * gate
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.out_proj(attended)
        return (output, present) if use_cache else output

    def _attend(
        self, query: Tensor, key: Tensor, value: Tensor, past_len: int
    ) -> Tensor:
        seq_len = query.shape[2]
        total_len = key.shape[2]
        enable_gqa = self.n_kv_heads != self.n_heads
        if self.window_size is None and past_len == 0:
            return F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=True,
                enable_gqa=enable_gqa,
            )
        if self.window_size is None and seq_len == 1:
            return F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=False,
                enable_gqa=enable_gqa,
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
            enable_gqa=enable_gqa,
        )
