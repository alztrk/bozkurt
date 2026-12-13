"""Nedensel oz-dikkat (v0.4: GQA + hibrit; v0.2: KV onbellegi).

KV onbellegi tasarimi:
- Saklanan K/V, GQA'da genisletilmemis (n_kv) bicimdedir; SDPA baslik
  cogaltmasini cekirdek icinde (enable_gqa) yapar, genisletilmis kopya
  bellekte olusmaz. Bellek kazanci buradan gelir.
- Yeni parca RoPE ile doner, sonra gecmisle birlestirilir (gecmis zaten donmus).
- use_cache=False ise cikti tek tensor; True ise (cikti, (K, V)) dondurulur.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.norm import RMSNorm
from bozkurt.model.rope import RotaryEmbedding, apply_rotary_embedding

KeyValue = tuple[Tensor, Tensor]


@dataclass(frozen=True, slots=True)
class KVCache:
    """Katman basina (K, V) ciftleri ve toplam islenmis token sayisi.

    Yerel katmanlarin KV'si pencereyle budanmis olabilir; bu yuzden mutlak
    uzunluk (length) saklanan dizilerden ayri tutulur. RoPE ofseti ve pencere
    maskesi bu mutlak degerle hesaplanir.
    """

    layers: tuple[KeyValue, ...]
    length: int


@dataclass(slots=True)
class StaticKVLayer:
    """Onceden ayrilmis tek katmanlik K/V tamponlari (yerinde yazma)."""

    key_buffer: Tensor
    value_buffer: Tensor
    length: int = 0

    @property
    def capacity(self) -> int:
        return self.key_buffer.shape[2]

    def write(self, offset: int, key: Tensor, value: Tensor) -> None:
        if offset != self.length:
            raise ValueError(
                f"statik cache yazma ofseti {offset}, beklenen {self.length} "
                "(bosluk/geri sarma once reset_length ile yapilmali)"
            )
        end = offset + key.shape[2]
        if end > self.capacity:
            raise ValueError(
                f"statik cache kapasitesi asildi: konum {end} > kapasite {self.capacity}"
            )
        if key.shape != value.shape or key.shape[0] != self.key_buffer.shape[0] \
                or key.shape[1] != self.key_buffer.shape[1] \
                or key.shape[3] != self.key_buffer.shape[3]:
            raise ValueError("statik cache yazma bicimi uyusmuyor")
        self.key_buffer[:, :, offset:end, :].copy_(key)
        self.value_buffer[:, :, offset:end, :].copy_(value)
        self.length = end

    def view(self, length: int) -> KeyValue:
        return (
            self.key_buffer[:, :, :length, :],
            self.value_buffer[:, :, :length, :],
        )


@dataclass(slots=True)
class StaticKVCache:
    """Uretim icin onceden ayrilmis cache (kopyalama yok, yerinde yazma).

    Dinamik KVCache'in tersine tensorler buyumez; kapasite basta sabitlenir.
    Yalnizca cikarimda (inference) kullanilmasi beklenir: yazma islemleri
    geri yayilimi desteklemez.
    """

    layers: list[StaticKVLayer]
    length: int = 0

    @classmethod
    def allocate(
        cls,
        layer_count: int,
        batch: int,
        n_kv_heads: int,
        capacity: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "StaticKVCache":
        if layer_count < 1 or capacity < 1:
            raise ValueError("katman/kapasite pozitif olmali")
        layers = [
            StaticKVLayer(
                key_buffer=torch.empty(
                    batch, n_kv_heads, capacity, head_dim, device=device, dtype=dtype
                ),
                value_buffer=torch.empty(
                    batch, n_kv_heads, capacity, head_dim, device=device, dtype=dtype
                ),
            )
            for _ in range(layer_count)
        ]
        return cls(layers=layers, length=0)

    def reset_length(self, length: int) -> None:
        """Toplam uzunlugu (ve katman uzunluklarin) geri alir (spekulatif rollback)."""
        self.length = length
        for layer in self.layers:
            layer.length = length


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
        absolute_offset: int = 0,
        use_cache: bool = False,
        static_layer: StaticKVLayer | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KeyValue | None]:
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

        if self.rotary is not None:
            cosine, sine = self.rotary.cos_sin(
                seq_len, x.device, x.dtype, position_offset=absolute_offset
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

        stored_past_len = 0
        if static_layer is not None:
            if past_key_value is not None:
                raise ValueError("dinamik ve statik cache birlikte kullanilamaz")
            static_layer.write(absolute_offset, key, value)
            key, value = static_layer.view(absolute_offset + seq_len)
            stored_past_len = absolute_offset
            present = None  # tamponlar model tarafinda tutulur
        else:
            if past_key_value is not None:
                stored_past_len = past_key_value[0].shape[2]
                if absolute_offset < stored_past_len:
                    raise ValueError(
                        "absolute_offset, saklanan gecmis uzunlugundan kucuk olamaz"
                    )
                key = torch.cat((past_key_value[0], key), dim=2)
                value = torch.cat((past_key_value[1], value), dim=2)
            present = (key, value) if use_cache else None
            if present is not None and self.window_size is not None:
                # Yerel katman: yalnizca pencere kadar KV tut (bellek siniri).
                present = (
                    present[0][:, :, -self.window_size :, :],
                    present[1][:, :, -self.window_size :, :],
                )

        attended = self._attend(
            query, key, value, absolute_offset, stored_past_len, key_padding_mask
        )
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
            attended = attended * gate
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.out_proj(attended)
        if use_cache or static_layer is not None:
            return output, present
        return output

    def _attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        absolute_offset: int,
        stored_past_len: int,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        seq_len = query.shape[2]
        total_len = key.shape[2]
        enable_gqa = self.n_kv_heads != self.n_heads
        if key_padding_mask is None and self.window_size is None and absolute_offset == 0:
            return F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=True,
                enable_gqa=enable_gqa,
            )
        if key_padding_mask is None and self.window_size is None and seq_len == 1:
            return F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=False,
                enable_gqa=enable_gqa,
            )
        # Saklanan anahtarlar mutlak konumlarda: en eskisi offset - stored_past_len.
        key_start = absolute_offset - stored_past_len
        positions = key_start + torch.arange(total_len, device=query.device)
        query_pos = (absolute_offset + torch.arange(seq_len, device=query.device)).view(-1, 1)
        allowed = positions.view(1, -1) <= query_pos
        if self.window_size is not None:
            allowed = allowed & (positions.view(1, -1) >= query_pos - self.window_size + 1)
        if key_padding_mask is not None:
            allowed = allowed.view(1, 1, seq_len, total_len) & key_padding_mask
            return F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=allowed,
                dropout_p=0.0,
                is_causal=False,
                enable_gqa=enable_gqa,
            )
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=allowed.view(1, 1, seq_len, total_len),
            dropout_p=0.0,
            is_causal=False,
            enable_gqa=enable_gqa,
        )
