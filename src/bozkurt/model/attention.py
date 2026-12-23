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

import os
from contextlib import nullcontext

# BOZKURT_SDPA_BACKEND=flash|efficient|cudnn|math ile SDPA backend'i zorlanir.
# Varsayilan: bos -> PyTorch kendi secer (davranis degismez). Zorlama, sessiz
# fallback'i onlemek icin olcumlerde kullanilir (desteklenmeyen kombinasyonda
# sdpa_kernel istisna firlatir).
# BOZKURT_SDPA_GQA=1: GQA'da KV genisletmesi yerine SDPA'ya enable_gqa gecir.
# A100 olcumu (torch 2.x, bf16, B8 H12 KV4 T512 D64, fwd+bwd): 0,517 -> 0,304 ms
# (1,7x). RTX 3060'ta enable_gqa math backend'e dusuyor (5,93 vs 0,36 ms) -
# bu yuzden varsayilan KAPALI; yalniz A100 firlatmalarinda acilir.
_GQA_NATIVE = os.environ.get("BOZKURT_SDPA_GQA", "0") == "1"

_SDPA_BACKEND = os.environ.get("BOZKURT_SDPA_BACKEND", "")
_SDPA_BACKENDS = {
    "flash": "FLASH_ATTENTION",
    "efficient": "EFFICIENT_ATTENTION",
    "cudnn": "CUDNN_ATTENTION",
    "math": "MATH",
}


def _sdpa_ctx():
    if not _SDPA_BACKEND:
        return nullcontext()
    name = _SDPA_BACKENDS.get(_SDPA_BACKEND.lower())
    backend = getattr(torch.nn.attention.SDPBackend, name or "", None)
    if backend is None:
        raise ValueError(f"bilinmeyen/desteklenmeyen SDPA backend: {_SDPA_BACKEND}")
    return torch.nn.attention.sdpa_kernel(backend)


_FLEX_MASK_CACHE: dict[tuple[int, int, int, torch.device], object] = {}
_FLEX_EAGER_WARNED = False


def _window_mask_mod(window_size: int):
    """FlexAttention pencere maskesi: kv <= q ve q - kv < pencere."""
    def mask_mod(_b, _h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (q_idx - kv_idx < window_size)

    return mask_mod


def _expand_kv(key: Tensor, value: Tensor, n_heads: int) -> tuple[Tensor, Tensor]:
    """GQA icin KV baslarini SDPA'nin hizli cekirdeklerine hazirla.

    Olculdu (RTX 3060, torch 2.11+cu128, Windows, bf16, B8 H8 KV4 T512 D64):
    `enable_gqa=True` yogun girdide math backend'e dusuyor (5,78 ms), KV
    genisletilince mem-efficient cekirdek calisiyor (0,15 ms, ~38x). Genisletme
    yalnizca KV uzerindedir ve Q'ya gore kucuktur (KV = Q / tekrar sayisi).
    """
    kv_heads = key.shape[1]
    if kv_heads == n_heads:
        return key, value
    if n_heads % kv_heads:
        raise ValueError(f"n_heads {n_heads} n_kv_heads {kv_heads} ile tam bolunmeli")
    repeat = n_heads // kv_heads
    return (
        key.repeat_interleave(repeat, dim=1),
        value.repeat_interleave(repeat, dim=1),
    )

KeyValue = tuple[Tensor, Tensor]


def _sdpa(query: Tensor, key: Tensor, value: Tensor, **kwargs) -> Tensor:
    """SDPA cagrisi: GQA'da ya KV genisletme ya enable_gqa (bkz. _GQA_NATIVE)."""
    if _GQA_NATIVE and key.shape[1] != query.shape[1]:
        return F.scaled_dot_product_attention(
            query, key, value, enable_gqa=True, **kwargs
        )
    key, value = _expand_kv(key, value, query.shape[1])
    return F.scaled_dot_product_attention(query, key, value, **kwargs)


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
    """Onceden ayrilmis tek katmanlik K/V tamponlari (yerinde yazma).

    Yerel (pencereli) katmanlarda tampon dairesel (ring) calisir: kapasite
    pencere kadardir, yazma fiziksel konuma sarar; `view` kronolojik sirali
    son `pencere` girdisini dondurur. `length` mantiksal toplam uzunluktur
    (kapasiteyi asabilir).
    """

    key_buffer: Tensor
    value_buffer: Tensor
    length: int = 0
    window: int | None = None

    @property
    def capacity(self) -> int:
        return self.key_buffer.shape[2]

    def write(self, offset: int, key: Tensor, value: Tensor) -> None:
        if offset != self.length:
            raise ValueError(
                f"statik cache yazma ofseti {offset}, beklenen {self.length} "
                "(bosluk/geri sarma once reset_length ile yapilmali)"
            )
        if key.shape != value.shape or key.shape[0] != self.key_buffer.shape[0] \
                or key.shape[1] != self.key_buffer.shape[1] \
                or key.shape[3] != self.key_buffer.shape[3]:
            raise ValueError("statik cache yazma bicimi uyusmuyor")
        seq_len = key.shape[2]
        if self.window is None:
            end = offset + seq_len
            if end > self.capacity:
                raise ValueError(
                    f"statik cache kapasitesi asildi: konum {end} > kapasite {self.capacity}"
                )
            self.key_buffer[:, :, offset:end, :].copy_(key)
            self.value_buffer[:, :, offset:end, :].copy_(value)
        else:
            window = self.capacity
            pos = offset % window
            done = 0
            while done < seq_len:
                take = min(seq_len - done, window - pos)
                self.key_buffer[:, :, pos:pos + take, :].copy_(key[:, :, done:done + take, :])
                self.value_buffer[:, :, pos:pos + take, :].copy_(value[:, :, done:done + take, :])
                done += take
                pos = (pos + take) % window
        self.length = offset + seq_len

    def view(self, length: int) -> KeyValue:
        if self.window is None:
            return (
                self.key_buffer[:, :, :length, :],
                self.value_buffer[:, :, :length, :],
            )
        valid = min(length, self.capacity)
        if valid == 0:
            return (
                self.key_buffer[:, :, :0, :],
                self.value_buffer[:, :, :0, :],
            )
        start = (length - valid) % self.capacity
        if start + valid <= self.capacity:
            return (
                self.key_buffer[:, :, start:start + valid, :],
                self.value_buffer[:, :, start:start + valid, :],
            )
        return (
            torch.cat(
                (self.key_buffer[:, :, start:, :], self.key_buffer[:, :, :valid - (self.capacity - start), :]),
                dim=2,
            ),
            torch.cat(
                (self.value_buffer[:, :, start:, :], self.value_buffer[:, :, :valid - (self.capacity - start), :]),
                dim=2,
            ),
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
        window_sizes: list[int | None] | None = None,
    ) -> "StaticKVCache":
        if layer_count < 1 or capacity < 1:
            raise ValueError("katman/kapasite pozitif olmali")
        if isinstance(n_kv_heads, (list, tuple)):
            if len(n_kv_heads) != layer_count:
                raise ValueError("katman basina KV listesi katman sayisi kadar olmali")
            kv_per_layer = list(n_kv_heads)
        else:
            kv_per_layer = [n_kv_heads] * layer_count
        if window_sizes is not None and len(window_sizes) != layer_count:
            raise ValueError("katman basina pencere listesi katman sayisi kadar olmali")
        layers = []
        for i, kv in enumerate(kv_per_layer):
            window = window_sizes[i] if window_sizes is not None else None
            layer_capacity = min(capacity, window) if window is not None else capacity
            layers.append(
                StaticKVLayer(
                    key_buffer=torch.empty(
                        batch, kv, layer_capacity, head_dim, device=device, dtype=dtype
                    ),
                    value_buffer=torch.empty(
                        batch, kv, layer_capacity, head_dim, device=device, dtype=dtype
                    ),
                    window=window,
                )
            )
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
                use_cache=config.rope_cache,
            )
            if self.rope_dim > 0
            else None
        )
        ternary = config.ternary_weights

        def lin(in_f: int, out_f: int) -> nn.Module:
            return make_linear(
                ternary, in_f, out_f, config.quant_scheme, config.quant_ratio,
                penalty=config.quant_penalty, debias=config.quant_debias,
                ema=config.quant_ema, ewgs=config.quant_ewgs,
                learn_scale=config.quant_learn_scale,
                init_on_lattice=config.quant_init_lattice,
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
            self.v_up = lin(self.latent_dim, self.n_kv_heads * config.head_dim)
        else:
            kv_dim = (config.n_heads + 2 * self.n_kv_heads) * config.head_dim
            self.qkv_proj = lin(config.d_model, kv_dim)
        self.out_proj = lin(config.d_model, config.d_model)
        self.q_norm = RMSNorm(config.head_dim, config.norm_eps, fused=config.fused_rms_norm) if config.qk_norm else None
        self.k_norm = RMSNorm(config.head_dim, config.norm_eps, fused=config.fused_rms_norm) if config.qk_norm else None
        self.sub_norm = RMSNorm(config.d_model, config.norm_eps, fused=config.fused_rms_norm) if config.subln else None
        self.gate_proj = (
            lin(config.d_model, config.n_heads)
            if config.gated_attention
            else None
        )
        self.window_backend = config.window_backend
        self.sgf_wells = config.sgf_wells
        self.sgf_window = config.sgf_window
        self.sgf_anchor = config.sgf_anchor

    def forward(
        self,
        x: Tensor,
        past_key_value: KeyValue | None = None,
        absolute_offset: int = 0,
        use_cache: bool = False,
        static_layer: StaticKVLayer | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, KeyValue | None]:
        if self.sgf_wells > 0:
            return self._forward_sgf(
                x, past_key_value, use_cache, static_layer, key_padding_mask
            )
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
            if self.rope_dim == self.head_dim:
                query = apply_rotary_embedding(query, cosine, sine)
                key = apply_rotary_embedding(key, cosine, sine)
            else:
                # NoPE kismi var: dondurulmus parcayla birlestir.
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
            # Ring tamponu yalnizca son pencereyi dondurur; stored_past_len
            # gorunumdeki gecmis kayit sayisidir (masked dikkat bunu kullanir).
            stored_past_len = key.shape[2] - seq_len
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

    # --- SGF-lite: sabit kuyular (pre-RoPE merge) + frame konumlari ---
    def _sgf_merge_wells(
        self, well_k: Tensor, well_v: Tensor, well_meta: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """En yakin centroid ciftlerini kutle agirlikli birlestir (budget'a inene kadar)."""
        batch, heads, count, _ = well_k.shape
        budget = self.sgf_wells
        if count <= budget:
            return well_k, well_v, well_meta
        flat_k = well_k.reshape(batch * heads, count, self.head_dim)
        flat_v = well_v.reshape(batch * heads, count, self.head_dim)
        flat_m = well_meta.reshape(batch * heads, count, 2)
        out_k, out_v, out_m = [], [], []
        for index in range(batch * heads):
            k_i, v_i, m_i = flat_k[index], flat_v[index], flat_m[index]
            # Gecisli toplu merge: her geciste ayrik en-yakin ciftler birlesir;
            # basliklar arasi adet farkini onlemek icin budget'a tam inilir.
            while k_i.shape[0] > budget:
                cur = k_i.shape[0]
                need = cur - budget
                dist = torch.cdist(k_i.float(), k_i.float())
                dist.fill_diagonal_(float("inf"))
                iu = torch.triu_indices(cur, cur, offset=1, device=k_i.device)
                pair_dist = dist[iu[0], iu[1]]
                keep_pairs = min(pair_dist.numel(), max(need * 8, need + 16))
                order = torch.topk(pair_dist, keep_pairs, largest=False).indices
                used = [False] * cur
                merged_rows_k, merged_rows_v, merged_rows_m = [], [], []
                merges_done = 0
                for pair_idx in order.tolist():
                    if merges_done >= need:
                        break
                    i, j = int(iu[0, pair_idx]), int(iu[1, pair_idx])
                    if used[i] or used[j]:
                        continue
                    used[i] = used[j] = True
                    mi, mj = m_i[i, 0], m_i[j, 0]
                    total = mi + mj
                    merged_rows_k.append((mi * k_i[i] + mj * k_i[j]) / total)
                    merged_rows_v.append((mi * v_i[i] + mj * v_i[j]) / total)
                    merged_rows_m.append(torch.stack([
                        total, (mi * m_i[i, 1] + mj * m_i[j, 1]) / total,
                    ]))
                    merges_done += 1
                if merges_done == 0:
                    break
                keep = [t for t in range(cur) if not used[t]]
                k_i = torch.cat([k_i[keep]] + [r.unsqueeze(0) for r in merged_rows_k])
                v_i = torch.cat([v_i[keep]] + [r.unsqueeze(0) for r in merged_rows_v])
                m_i = torch.cat([m_i[keep]] + [r.unsqueeze(0) for r in merged_rows_m])
            out_k.append(k_i)
            out_v.append(v_i)
            out_m.append(m_i)
        new_count = out_k[0].shape[0]
        return (
            torch.stack(out_k).view(batch, heads, new_count, self.head_dim),
            torch.stack(out_v).view(batch, heads, new_count, self.head_dim),
            torch.stack(out_m).view(batch, heads, new_count, 2),
        )

    def _forward_sgf_chunk(
        self,
        x: Tensor,
        past: tuple | None,
        key_padding_mask: Tensor | None,
    ) -> tuple[Tensor, tuple]:
        """Tek chunk (<= pencere boyutu) icin SGF adimi; chunk pencereye islenir."""
        batch, seq_len, _ = x.shape
        device = x.device
        proj_input = self.sub_norm(x) if self.sub_norm is not None else x
        qkv = self.qkv_proj(proj_input).view(
            batch, seq_len, self.n_heads + 2 * self.n_kv_heads, self.head_dim
        )
        query = qkv[:, :, : self.n_heads].transpose(1, 2)
        kpre = qkv[:, :, self.n_heads : self.n_heads + self.n_kv_heads].transpose(1, 2)
        value = qkv[:, :, self.n_heads + self.n_kv_heads :].transpose(1, 2)
        if self.q_norm is not None:
            query = self.q_norm(query)
            kpre = self.k_norm(kpre)

        empty_k = x.new_empty(batch, self.n_kv_heads, 0, self.head_dim)
        empty_m = x.new_empty(batch, self.n_kv_heads, 0, 2)
        if past is None:
            anchor_k = anchor_v = well_k = well_v = win_k = win_v = empty_k
            well_meta = empty_m
            win_pos = x.new_empty(batch, 0, dtype=torch.long)
            true_len = 0
        else:
            (anchor_k, anchor_v, well_k, well_v, well_meta,
             win_k, win_v, win_pos, true_len_t) = past
            true_len = int(true_len_t.item())

        positions = true_len + torch.arange(seq_len, device=device)
        # Anchor: ilk sgf_anchor token tam saklanir.
        anchor_take = (positions < self.sgf_anchor).nonzero(as_tuple=False).flatten()
        if anchor_take.numel() > 0:
            idx = anchor_take.to(device)
            anchor_k = torch.cat([anchor_k, kpre.index_select(2, idx)], dim=2)
            anchor_v = torch.cat([anchor_v, value.index_select(2, idx)], dim=2)
        rest = (positions >= self.sgf_anchor).nonzero(as_tuple=False).flatten().to(device)
        if rest.numel() > 0:
            cand_k, cand_v = kpre.index_select(2, rest), value.index_select(2, rest)
            cand_pos = positions.index_select(0, rest).unsqueeze(0).expand(batch, -1)
            win_k = torch.cat([win_k, cand_k], dim=2)
            win_v = torch.cat([win_v, cand_v], dim=2)
            win_pos = torch.cat([win_pos, cand_pos], dim=1)
            overflow = win_k.shape[2] - self.sgf_window
            if overflow > 0:
                over_k = win_k[:, :, :overflow]
                over_v = win_v[:, :, :overflow]
                over_pos = win_pos[:, :overflow].float()
                over_meta = torch.stack(
                    [torch.ones_like(over_pos), over_pos], dim=-1
                ).unsqueeze(1).expand(-1, self.n_kv_heads, -1, -1).contiguous()
                well_k = torch.cat([well_k, over_k], dim=2)
                well_v = torch.cat([well_v, over_v], dim=2)
                well_meta = torch.cat([well_meta, over_meta], dim=2)
                win_k, win_v = win_k[:, :, overflow:], win_v[:, :, overflow:]
                win_pos = win_pos[:, overflow:]
                well_k, well_v, well_meta = self._sgf_merge_wells(well_k, well_v, well_meta)

        # Frame: [anchor][wells(rep_pos sirali)][pencere] konumlari contiguous.
        order = torch.argsort(well_meta[:, :, :, 1], dim=2)
        expand_idx = order.unsqueeze(-1).expand(-1, -1, -1, self.head_dim)
        well_k = torch.gather(well_k, 2, expand_idx)
        well_v = torch.gather(well_v, 2, expand_idx)
        well_meta = torch.gather(well_meta, 2, order.unsqueeze(-1).expand(-1, -1, -1, 2))

        n_anchor, n_wells, n_win = anchor_k.shape[2], well_k.shape[2], win_k.shape[2]
        key_pre = torch.cat([anchor_k, well_k, win_k], dim=2)
        value_all = torch.cat([anchor_v, well_v, win_v], dim=2)
        total_presented = key_pre.shape[2]
        if self.rotary is not None:
            cosine, sine = self.rotary.cos_sin(total_presented, device, x.dtype)
            key = torch.cat(
                (apply_rotary_embedding(key_pre[..., : self.rope_dim], cosine, sine),
                 key_pre[..., self.rope_dim :]),
                dim=-1,
            )
            query_offset = total_presented - seq_len
            q_cosine, q_sine = self.rotary.cos_sin(
                seq_len, device, x.dtype, position_offset=query_offset
            )
            query = torch.cat(
                (apply_rotary_embedding(query[..., : self.rope_dim], q_cosine, q_sine),
                 query[..., self.rope_dim :]),
                dim=-1,
            )
        else:
            key = key_pre

        if key_padding_mask is None and seq_len == 1:
            attended = _sdpa(
                query, key, value_all, dropout_p=0.0, is_causal=False,
            )
        else:
            key_pos = torch.arange(total_presented, device=device).view(1, 1, 1, -1)
            query_pos = (total_presented - seq_len
                         + torch.arange(seq_len, device=device)).view(1, 1, -1, 1)
            mask = key_pos <= query_pos
            if key_padding_mask is not None:
                mask = mask & key_padding_mask
            attended = _sdpa(
                query, key, value_all, attn_mask=mask, dropout_p=0.0,
                is_causal=False,
            )
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x)).transpose(1, 2).unsqueeze(-1)
            attended = attended * gate
        attended = attended.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        output = self.out_proj(attended)
        present = (
            anchor_k, anchor_v, well_k, well_v, well_meta,
            win_k, win_v, win_pos,
            torch.tensor(true_len + seq_len, device=device),
        )
        return output, present

    def _forward_sgf(
        self,
        x: Tensor,
        past_key_value: KeyValue | None = None,
        use_cache: bool = False,
        static_layer: StaticKVLayer | None = None,
        key_padding_mask: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, tuple]:
        if static_layer is not None:
            raise RuntimeError("SGF statik cache desteklemiyor; dinamik cache kullanin")
        if key_padding_mask is not None:
            # Sikistirilmis anahtar konumlari padding maskesiyle birebir eslesmez;
            # sessiz yanlis sonuc yerine acik hata ver.
            raise RuntimeError("SGF padded batch desteklemiyor (key_padding_mask=None kullanin)")
        seq_len = x.shape[1]
        if seq_len <= self.sgf_window:
            output, present = self._forward_sgf_chunk(x, past_key_value, key_padding_mask)
            return (output, present) if use_cache else output
        outputs, present = [], past_key_value
        for start in range(0, seq_len, self.sgf_window):
            piece, present = self._forward_sgf_chunk(
                x[:, start : start + self.sgf_window], present, key_padding_mask
            )
            outputs.append(piece)
        return (torch.cat(outputs, dim=1), present) if use_cache else torch.cat(outputs, dim=1)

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
        past_key = past_value = None
        new_latent = latent
        if past_key_value is not None:
            past_latent, past_k_rope = past_key_value[:2]
            if len(past_key_value) > 2:
                past_key, past_value = past_key_value[2], past_key_value[3]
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

        # Incremental projeksiyon: gecmis latent'ler yeniden projekte edilmez;
        # yalnizca yeni dilim k_up/v_up'tan gecer, proje edilmis onek cache'ten gelir.
        def project(lat: Tensor, kr: Tensor):
            parts: list[Tensor] = []
            if self.rope_dim > 0:
                parts.append(kr)
            if self.k_up is not None:
                body = self.k_up(lat).view(
                    batch, lat.shape[2], self.n_kv_heads, self.head_dim - self.rope_dim
                ).transpose(1, 2)
                parts.append(body)
            k = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
            if self.k_norm is not None:
                k = self.k_norm(k)
            v = self.v_up(lat).view(
                batch, lat.shape[2], self.n_kv_heads, self.head_dim
            ).transpose(1, 2)
            return k, v

        new_key, new_value = project(new_latent, k_rope[:, :, stored_past_len:, :] if self.rope_dim > 0 else k_rope)
        if past_key is not None:
            key = torch.cat((past_key, new_key), dim=2)
            value = torch.cat((past_value, new_value), dim=2)
        else:
            key, value = new_key, new_value
        present = (latent, k_rope, key, value) if use_cache else None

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
            with _sdpa_ctx():
                return _sdpa(
                    query, key, value, dropout_p=0.0, is_causal=True,
                )
        if key_padding_mask is None and self.window_size is None and seq_len == 1:
            with _sdpa_ctx():
                return _sdpa(
                    query, key, value, dropout_p=0.0, is_causal=False,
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
        global _FLEX_EAGER_WARNED
        if query.is_cuda and not torch.compiler.is_compiling() and not _FLEX_EAGER_WARNED:
            # Eager flex_attention unfused calisir ve tam skor matrisini
            # materialize eder; egitim trunk'i derlenmeli (bkz. perf-plan).
            _FLEX_EAGER_WARNED = True
            import warnings

            warnings.warn(
                "FlexAttention derlenmeden cagriliyor (unfused yol, skor matrisi "
                "materialize edilir); egitimde torch.compile kullanin",
                stacklevel=2,
            )
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        seq_len = query.shape[2]
        total_len = key.shape[2]
        cache_key = (int(self.window_size), seq_len, total_len, query.device)
        block_mask = _FLEX_MASK_CACHE.get(cache_key)
        if block_mask is None:
            block_mask = create_block_mask(
                _window_mask_mod(int(self.window_size)),
                None,
                None,
                seq_len,
                total_len,
                device=query.device,
            )
            _FLEX_MASK_CACHE[cache_key] = block_mask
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
        # Saklanan anahtarlar mutlak konumlarda: en eskisi offset - stored_past_len.
        key_start = absolute_offset - stored_past_len
        positions = key_start + torch.arange(total_len, device=query.device)
        query_pos = (absolute_offset + torch.arange(seq_len, device=query.device)).view(-1, 1)
        allowed = positions.view(1, -1) <= query_pos
        if self.window_size is not None:
            allowed = allowed & (positions.view(1, -1) >= query_pos - self.window_size + 1)
        if key_padding_mask is not None:
            allowed = allowed.view(1, 1, seq_len, total_len) & key_padding_mask
            return _sdpa(
                query,
                key,
                value,
                attn_mask=allowed,
                dropout_p=0.0,
                is_causal=False,
            )
        return _sdpa(
            query,
            key,
            value,
            attn_mask=allowed.view(1, 1, seq_len, total_len),
            dropout_p=0.0,
            is_causal=False,
        )
