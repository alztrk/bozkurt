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
from bozkurt.model.ternary import make_linear


def _window_mask_mod(window_size: int):
    """FlexAttention pencere maskesi: kv <= q ve q - kv < pencere."""
    def mask_mod(_b, _h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (q_idx - kv_idx < window_size)

    return mask_mod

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
        n_kv_heads: int | list[int],
        capacity: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "StaticKVCache":
        if layer_count < 1 or capacity < 1:
            raise ValueError("katman/kapasite pozitif olmali")
        if isinstance(n_kv_heads, (list, tuple)):
            if len(n_kv_heads) != layer_count:
                raise ValueError("katman basina KV listesi katman sayisi kadar olmali")
            kv_per_layer = list(n_kv_heads)
        else:
            kv_per_layer = [n_kv_heads] * layer_count
        layers = [
            StaticKVLayer(
                key_buffer=torch.empty(
                    batch, kv, capacity, head_dim, device=device, dtype=dtype
                ),
                value_buffer=torch.empty(
                    batch, kv, capacity, head_dim, device=device, dtype=dtype
                ),
            )
            for kv in kv_per_layer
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
        self.n_kv_heads = config.layer_n_kv_heads(layer_index)
        self.head_dim = config.head_dim
        self.window_size = config.layer_window_size(layer_index)
        # Latent KV yalniz global katmanlarda (pencere katmanlari normal yolda).
        self.latent_mode = (
            config.latent_kv_dim is not None and config.is_global_layer(layer_index)
        )
        self.latent_dim = config.latent_kv_dim or 0
        layer_rope_dim = config.layer_rope_dim(layer_index)
        if self.latent_mode:
            # Decoupled RoPE: NoPE katmani degilse latent_rope_dim kullanilir.
            self.rope_dim = config.latent_rope_dim if layer_rope_dim > 0 else 0
        else:
            self.rope_dim = layer_rope_dim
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
        ternary = config.ternary_weights

        def lin(in_f: int, out_f: int) -> nn.Module:
            return make_linear(
                ternary, in_f, out_f, config.quant_scheme, config.quant_ratio,
                penalty=config.quant_penalty, debias=config.quant_debias,
                ema=config.quant_ema,
            )

        if self.latent_mode:
            self.q_proj = lin(config.d_model, config.n_heads * config.head_dim)
            self.kv_down = lin(config.d_model, self.latent_dim)
            self.k_rope_proj = (
                lin(config.d_model, self.n_kv_heads * self.rope_dim)
                if self.rope_dim > 0
                else None
            )
            body_dim = self.head_dim - self.rope_dim
            self.k_up = (
                lin(self.latent_dim, self.n_kv_heads * body_dim)
                if body_dim > 0
                else None
            )
            self.v_up = make_linear(
                ternary, self.latent_dim, self.n_kv_heads * config.head_dim
            )
        else:
            kv_dim = (config.n_heads + 2 * self.n_kv_heads) * config.head_dim
            self.qkv_proj = lin(config.d_model, kv_dim)
        self.out_proj = lin(config.d_model, config.d_model)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps) if config.qk_norm else None
        self.sub_norm = RMSNorm(config.d_model, config.norm_eps) if config.subln else None
        self.gate_proj = (
            lin(config.d_model, config.n_heads)
            if config.gated_attention
            else None
        )
        self.window_backend = config.window_backend
        self._flex_masks: dict[tuple[int, int, torch.device], object] = {}

    def forward(
        self,
        x: Tensor,
        past_key_value: KeyValue | None = None,
        absolute_offset: int = 0,
        use_cache: bool = False,
        static_layer: StaticKVLayer | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KeyValue | None]:
        if self.latent_mode:
            return self._forward_latent(
                x, past_key_value, absolute_offset, use_cache, static_layer,
                key_padding_mask,
            )
        batch, seq_len, _ = x.shape
        qkv_input = self.sub_norm(x) if self.sub_norm is not None else x
        qkv = self.qkv_proj(qkv_input).view(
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

    def _forward_latent(
        self,
        x: Tensor,
        past_key_value: KeyValue | None = None,
        absolute_offset: int = 0,
        use_cache: bool = False,
        static_layer: StaticKVLayer | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KeyValue | None]:
        """Latent KV yolu: cache (c_KV, k_rope) ciftini saklar.

        Dinamik cache kaydi: c [B,1,T,latent], k_rope [B,n_kv,T,rope_dim].
        Statik cache desteklenmez (tampon bicimi K/V varsayar).
        """
        if static_layer is not None:
            raise RuntimeError(
                "latent KV statik cache desteklemiyor; dinamik cache kullanin"
            )
        batch, seq_len, _ = x.shape
        proj_input = self.sub_norm(x) if self.sub_norm is not None else x
        query = self.q_proj(proj_input).view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            query = self.q_norm(query)
        latent = self.kv_down(proj_input).unsqueeze(1)  # [B,1,T,latent]
        if self.rope_dim > 0:
            k_rope = (
                self.k_rope_proj(proj_input)
                .view(batch, seq_len, self.n_kv_heads, self.rope_dim)
                .transpose(1, 2)
            )
        else:
            k_rope = x.new_empty(batch, self.n_kv_heads, seq_len, 0)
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
            k_rope = apply_rotary_embedding(k_rope, cosine, sine)

        stored_past_len = 0
        if past_key_value is not None:
            past_latent, past_k_rope = past_key_value
            stored_past_len = int(past_latent.shape[2])
            if absolute_offset < stored_past_len:
                raise ValueError(
                    "absolute_offset, saklanan gecmis uzunlugundan kucuk olamaz"
                )
            latent = torch.cat((past_latent, latent), dim=2)
            if self.rope_dim > 0:
                k_rope = torch.cat((past_k_rope, k_rope), dim=2)
            else:
                k_rope = k_rope.new_empty(batch, self.n_kv_heads, latent.shape[2], 0)
        present = (latent, k_rope) if use_cache else None

        parts: list[Tensor] = []
        if self.rope_dim > 0:
            parts.append(k_rope)
        if self.k_up is not None:
            body = self.k_up(latent).view(
                batch, latent.shape[2], self.n_kv_heads, self.head_dim - self.rope_dim
            ).transpose(1, 2)
            parts.append(body)
        key = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        if self.k_norm is not None:
            key = self.k_norm(key)
        value = self.v_up(latent).view(
            batch, latent.shape[2], self.n_kv_heads, self.head_dim
        ).transpose(1, 2)

        attended = self._attend(
            query, key, value, absolute_offset, stored_past_len, key_padding_mask
        )
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
            attended = attended * gate
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.out_proj(attended)
        if use_cache:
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
        if (
            self.window_backend == "flex"
            and self.window_size is not None
            and key_padding_mask is None
            and absolute_offset == 0
            and stored_past_len == 0
            and total_len == seq_len
            and query.is_cuda
        ):
            return self._attend_flex(query, key, value, enable_gqa)
        return self._attend_masked(
            query, key, value, absolute_offset, stored_past_len, key_padding_mask
        )

    def _attend_flex(
        self, query: Tensor, key: Tensor, value: Tensor, enable_gqa: bool
    ) -> Tensor:
        """FlexAttention ile blok-pençereli dikkat (kernel bloksal atlama yapar)."""
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        seq_len = query.shape[2]
        total_len = key.shape[2]
        cache_key = (seq_len, total_len, query.device)
        block_mask = self._flex_masks.get(cache_key)
        if block_mask is None:
            block_mask = create_block_mask(
                _window_mask_mod(int(self.window_size)),
                None,
                None,
                seq_len,
                total_len,
                device=query.device,
            )
            self._flex_masks[cache_key] = block_mask
        return flex_attention(
            query, key, value, block_mask=block_mask, enable_gqa=enable_gqa
        )

    def _attend_masked(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        absolute_offset: int,
        stored_past_len: int,
        key_padding_mask: Tensor | None,
    ) -> Tensor:
        seq_len = query.shape[2]
        total_len = key.shape[2]
        enable_gqa = self.n_kv_heads != self.n_heads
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
