"""Hibrit katman yigini: dikkat ve yinelemeli bloklari oranli karistirir.

Katman plani
-------------
``n_layers`` katmanin ``recurrent_ratio`` kadari yinelemeli (RWKV-7 tarzi WKV-7
ya da RG-LRU), geri kalani mevcut ``TransformerBlock`` (dikkat) olur. Yerlesim:

- ``interleaved``: yinelemeli katmanlar esit araliklarla dagitilir
  (Bresenham-benzeri tamsayi dagitimi; ornek 4 katman %50 -> A R A R).
- ``recurrent_first``: once tum yinelemeli katmanlar, sonra dikkat.
- ``attention_first``: once dikkat, sonra yinelemeli.

MoE secenegi
------------
``moe=True`` iken her katmanin FFN'i ``MoEFFN`` ile degistirilir: dikkat
katmanlarinda SwiGLU, RWKV-7 katmanlarinda kanal-karisma (Squared ReLU) yerine.
RG-LRU katmanlarinda MoE desteklenmez (bu modulde hata verir).

Dikkat katmanlari
-----------------
``TransformerBlock`` taban ``ModelConfig``'i ile kurulur; katman indeksi
olarak yigindaki *dikkat sirasi* (0, 1, ...) verilir. Boylece pencere/global
deseni yalnizca dikkat katmanlari uzerinde isler. GQA ``base.n_kv_heads`` ile
ayarlanir (``None`` = MHA).

Parametre sayisi
----------------
``HybridConfig.parameter_count`` analitik toplamdir ve
``HybridDecoder.parameter_count()`` ile dogrulanmalidir (harness bunu assert
eder). Ayni butceye yaklastirmak icin ``match_parameter_budget`` d_model
(head_dim 64 sabit) ve ffn oranini tarar.

Inference durumu
----------------
``inference_state_bytes`` bir yiginin cikarimda tuttugu yinelemeli durumu
(RWKV-7: baslik basina dv x dk matris; RG-LRU: kanal basina skaler) ve KV
onbellegini (dikkat katmanlari; yerel pencerede min(seq, pencere)) bayt
cinsinden hesaplar. MoE ek durum tutmaz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.block import TransformerBlock
from bozkurt.model.moe import MoEFFN
from bozkurt.model.norm import RMSNorm
from bozkurt.model.recurrent_alt import RGLRUBlock, RWKV7Block

RecurrentKind = Literal["rwkv7", "rglru"]
Layout = Literal["interleaved", "recurrent_first", "attention_first"]
LayerKind = Literal["attention", "rwkv7", "rglru"]

RECURRENT_KINDS: tuple[str, ...] = ("rwkv7", "rglru")
LAYOUTS: tuple[str, ...] = ("interleaved", "recurrent_first", "attention_first")
LAYER_KINDS: tuple[str, ...] = ("attention", "rwkv7", "rglru")

_LAYER_TAGS = {"attention": "A", "rwkv7": "R", "rglru": "G"}


# --- Katman plani ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LayerSpec:
    """Tek katmanin temel turu ve MoE degistirmesi.

    ``kind`` temel bloktur; ``moe`` bir *modifier*'dir (FFN'in MoEFFN olmasi).
    ``label`` kisa gosterim: A/R/G, MoE'de onunde M (MA, MR).
    """

    kind: LayerKind
    moe: bool = False

    @property
    def label(self) -> str:
        tag = _LAYER_TAGS[self.kind]
        return f"M{tag}" if self.moe else tag


def build_layer_plan(
    n_layers: int,
    recurrent_ratio: float,
    layout: Layout = "interleaved",
    recurrent_kind: RecurrentKind = "rwkv7",
    moe: bool = False,
) -> list[LayerSpec]:
    """Katman listesini kurar (bkz. modul docstring'i).

    ``recurrent_ratio`` [0, 1] araliginda; yinelemeli katman sayisi
    ``round(n_layers * recurrent_ratio)``. ``interleaved`` dagitim
    ``floor((i+1)*n_rec/n) > floor(i*n_rec/n)`` ile esit araliklidir.
    """
    if n_layers < 1:
        raise ValueError("n_layers pozitif olmali")
    if not 0.0 <= recurrent_ratio <= 1.0:
        raise ValueError("recurrent_ratio [0, 1] araliginda olmali")
    if layout not in LAYOUTS:
        raise ValueError(f"bilinmeyen yerlesim: {layout!r} (secenekler: {LAYOUTS})")
    if recurrent_kind not in RECURRENT_KINDS:
        raise ValueError(
            f"bilinmeyen yinelemeli tur: {recurrent_kind!r} (secenekler: {RECURRENT_KINDS})"
        )
    n_rec = min(n_layers, max(0, int(round(n_layers * recurrent_ratio))))
    if layout == "interleaved":
        flags = [
            ((index + 1) * n_rec) // n_layers > (index * n_rec) // n_layers
            for index in range(n_layers)
        ]
    elif layout == "recurrent_first":
        flags = [True] * n_rec + [False] * (n_layers - n_rec)
    else:  # attention_first
        flags = [False] * (n_layers - n_rec) + [True] * n_rec
    return [
        LayerSpec(recurrent_kind if recurrent else "attention", moe=moe)
        for recurrent in flags
    ]


def plan_label(plan: list[LayerSpec]) -> str:
    """Kisa plan gosterimi: ornek ``A R A R`` (MoE: ``MA MR``)."""
    return " ".join(spec.label for spec in plan)


# --- MoE sarmalayicilari ----------------------------------------------------------


class MoEAttentionBlock(nn.Module):
    """TransformerBlock; FFN'i MoEFFN ile degistirilmis."""

    def __init__(
        self,
        base: ModelConfig,
        layer_index: int,
        n_experts: int = 4,
        top_k: int = 2,
        expert_ffn_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.block = TransformerBlock(base, layer_index=layer_index)
        self.block.feed_forward = MoEFFN(
            base,
            n_experts=n_experts,
            top_k=top_k,
            expert_ffn_dim=expert_ffn_dim,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class MoERWKV7Block(nn.Module):
    """RWKV7Block; kanal-karisma FFN'i MoEFFN ile degistirilmis."""

    def __init__(
        self,
        base: ModelConfig,
        n_experts: int = 4,
        top_k: int = 2,
        expert_ffn_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.block = RWKV7Block(
            base.d_model, base.ffn_dim, base.n_heads, base.norm_eps
        )
        self.block.channel_mix = MoEFFN(
            base,
            n_experts=n_experts,
            top_k=top_k,
            expert_ffn_dim=expert_ffn_dim,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


# --- Konfigurasyon ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HybridConfig:
    """Hibrit yigin yapilandirmasi: taban ModelConfig + karisim alanlari."""

    base: ModelConfig
    recurrent_ratio: float = 0.5
    recurrent_kind: RecurrentKind = "rwkv7"
    layout: Layout = "interleaved"
    moe: bool = False
    moe_experts: int = 4
    moe_top_k: int = 2
    moe_expert_ffn_dim: int | None = None
    rglru_window: int | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.recurrent_ratio <= 1.0:
            raise ValueError("recurrent_ratio [0, 1] araliginda olmali")
        if self.layout not in LAYOUTS:
            raise ValueError(f"bilinmeyen yerlesim: {self.layout!r}")
        if self.recurrent_kind not in RECURRENT_KINDS:
            raise ValueError(f"bilinmeyen yinelemeli tur: {self.recurrent_kind!r}")
        if self.moe_experts < 1:
            raise ValueError("moe_experts en az 1 olmali")
        if not 1 <= self.moe_top_k <= self.moe_experts:
            raise ValueError("moe_top_k [1, moe_experts] araliginda olmali")
        if self.rglru_window is not None and self.rglru_window < 1:
            raise ValueError("rglru_window pozitif olmali")
        if self.base.loop_count != 1:
            raise ValueError("hibrit yigin loop_count=1 gerektirir")
        if self.base.mtp_depth != 0:
            raise ValueError("hibrit yigin MTP basliklari desteklemiyor")
        if self.base.latent_kv_dim is not None or self.base.sgf_wells > 0:
            raise ValueError("hibrit yigin latent KV / SGF desteklemiyor")
        if self.base.ternary_weights:
            raise ValueError("hibrit yigin ternary agirliklari desteklemiyor")
        if self.moe and any(spec.kind == "rglru" for spec in self.layer_plan):
            raise ValueError("MoE yalnizca attention veya rwkv7 katmanlarina uygulanabilir")

    # --- Plan ---

    @property
    def layer_plan(self) -> list[LayerSpec]:
        return build_layer_plan(
            self.base.n_layers,
            self.recurrent_ratio,
            self.layout,
            self.recurrent_kind,
            moe=self.moe,
        )

    @property
    def n_recurrent(self) -> int:
        return sum(1 for spec in self.layer_plan if spec.kind != "attention")

    @property
    def n_attention(self) -> int:
        return self.base.n_layers - self.n_recurrent

    @property
    def plan_label(self) -> str:
        return plan_label(self.layer_plan)

    # --- Parametreler ---

    def expert_ffn_dim(self) -> int:
        return (
            self.base.ffn_dim
            if self.moe_expert_ffn_dim is None
            else self.moe_expert_ffn_dim
        )

    def _moe_parameter_count(self) -> int:
        """Tek MoEFFN'in parametresi: router + E uzman (paylasilan uzman yok)."""
        d = self.base.d_model
        experts = self.moe_experts * 3 * d * self.expert_ffn_dim()
        sub_norm = d if self.base.subln else 0
        return d * self.moe_experts + experts + sub_norm

    @property
    def parameter_count(self) -> int:
        """Analitik toplam parametre (HybridDecoder.parameter_count ile ayni olmali).

        Varsayilan bayraklar disinda qk_norm/sandwich/gated_attention/subln
        katki paylari da eklenir; latent KV/SGF/ternary/loop/MTP reddedilir.
        """
        base = self.base
        d, f = base.d_model, base.ffn_dim
        total = base.vocab_size * d + d  # tied gomme + final norm
        moe_params = self._moe_parameter_count()
        attention_index = 0
        for spec in self.layer_plan:
            if spec.kind == "attention":
                n_kv = base.layer_n_kv_heads(attention_index)
                attn = (base.n_heads + 2 * n_kv) * base.head_dim * d + d * d
                extras = 2 * d
                if base.qk_norm:
                    extras += 2 * base.head_dim
                if base.sandwich_norm:
                    extras += 2 * d
                if base.gated_attention:
                    extras += d * base.n_heads
                if base.subln:
                    extras += 2 * d
                dense_ffn = 3 * d * f + (d if base.subln else 0)
                total += attn + extras + (moe_params if spec.moe else dense_ffn)
                attention_index += 1
            elif spec.kind == "rwkv7":
                if spec.moe:
                    # WKV-7 zaman karisimi 7d^2+5d, iki norm 2d, MoE kanal karisimi.
                    total += 7 * d * d + 7 * d + moe_params
                else:
                    total += 7 * d * d + 2 * d * f + 8 * d
            else:  # rglru
                total += 5 * d * d + 3 * d * f + 3 * d
                if self.rglru_window is not None:
                    total += 4 * d * d + d
        return total

    @property
    def moe_layer_count(self) -> int:
        return sum(1 for spec in self.layer_plan if spec.moe)

    @property
    def inactive_moe_parameters(self) -> int:
        """Token basina calismayan uzman parametresi (aktif sayim icin)."""
        expert = 3 * self.base.d_model * self.expert_ffn_dim()
        return self.moe_layer_count * (self.moe_experts - self.moe_top_k) * expert

    @property
    def active_parameter_count(self) -> int:
        return self.parameter_count - self.inactive_moe_parameters

    # --- Inference durumu ---

    def inference_state_bytes(
        self,
        seq_len: int,
        batch: int = 1,
        dtype: torch.dtype = torch.float32,
    ) -> dict:
        """Cikarim durumu: yinelemeli state + KV cache baytlari (katman bazinda).

        - RWKV-7: baslik basina (dv x dk) matris -> batch*H*head_dim^2 eleman.
        - RG-LRU: kanal basina skaler -> batch*d_model eleman.
        - Dikkat: K ve V -> batch*n_kv*konum*head_dim*2 eleman; pencere varsa
          konum = min(seq_len, pencere).
        - RG-LRU pencereli ise (Griffin tarzi) ek pencere dikkati KV'si
          (MHA, n_heads) ayni sekilde sayilir.
        """
        if seq_len < 1 or batch < 1:
            raise ValueError("seq_len ve batch pozitif olmali")
        itemsize = torch.empty(0, dtype=dtype).element_size()
        base = self.base
        per_layer: list[dict] = []
        attention_index = 0
        for index, spec in enumerate(self.layer_plan):
            recurrent = kv = 0
            if spec.kind == "attention":
                n_kv = base.layer_n_kv_heads(attention_index)
                window = base.layer_window_size(attention_index)
                positions = seq_len if window is None else min(seq_len, window)
                kv = batch * n_kv * positions * base.head_dim * 2 * itemsize
                attention_index += 1
            elif spec.kind == "rwkv7":
                recurrent = batch * base.n_heads * base.head_dim * base.head_dim * itemsize
            else:  # rglru
                recurrent = batch * base.d_model * itemsize
                if self.rglru_window is not None:
                    positions = min(seq_len, self.rglru_window)
                    kv = batch * base.n_heads * positions * base.head_dim * 2 * itemsize
            per_layer.append(
                {
                    "layer": index,
                    "kind": spec.label,
                    "recurrent_state_bytes": recurrent,
                    "kv_cache_bytes": kv,
                }
            )
        recurrent_total = sum(item["recurrent_state_bytes"] for item in per_layer)
        kv_total = sum(item["kv_cache_bytes"] for item in per_layer)
        return {
            "seq_len": seq_len,
            "batch": batch,
            "dtype": str(dtype),
            "recurrent_state_bytes": recurrent_total,
            "kv_cache_bytes": kv_total,
            "total_bytes": recurrent_total + kv_total,
            "per_layer": per_layer,
        }


def inference_state_bytes(
    config: HybridConfig,
    seq_len: int,
    batch: int = 1,
    dtype: torch.dtype = torch.float32,
) -> dict:
    """``HybridConfig.inference_state_bytes`` icin modul duzeyi kisayol."""
    return config.inference_state_bytes(seq_len, batch=batch, dtype=dtype)


# --- Parametre butcesi esitleme --------------------------------------------------


def match_parameter_budget(
    config: HybridConfig,
    target: int,
    d_model_grid: tuple[int, ...] = (64, 128, 192, 256, 320, 384, 448, 512),
    ffn_ratios: tuple[float, ...] = tuple(1.0 + 0.125 * index for index in range(25)),
) -> HybridConfig:
    """d_model (head_dim 64 sabit) ve ffn oranini tarayarak hedefe yaklastirir.

    Yalnizca yeni bir HybridConfig uretir; karisim alanlari (oran, yerlesim,
    MoE ayarlari) korunur. ``base.n_kv_heads`` yeni baslik sayisini bolmelidir;
    uymayan adaylar atlanir.
    """
    if target < 1:
        raise ValueError("target pozitif olmali")
    best = config
    best_err = abs(config.parameter_count - target)
    for d_model in d_model_grid:
        if d_model % 64 != 0:
            continue
        n_heads = d_model // 64
        n_kv = config.base.n_kv_heads
        if n_kv is not None and n_heads % n_kv != 0:
            continue
        for ratio in ffn_ratios:
            ffn_dim = int(d_model * ratio)
            if ffn_dim < 1:
                continue
            candidate = replace(
                config,
                base=replace(
                    config.base,
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_dim=ffn_dim,
                ),
            )
            error = abs(candidate.parameter_count - target)
            if error < best_err:
                best, best_err = candidate, error
    return best


# --- Decoder ---------------------------------------------------------------------


class HybridDecoder(nn.Module):
    """tied gomme + hibrit blok yigini + final norm + LM basligi (cachesiz)."""

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.config = config
        base = config.base
        self.token_embedding = nn.Embedding(base.vocab_size, base.d_model)
        blocks: list[nn.Module] = []
        attention_index = 0
        for spec in config.layer_plan:
            blocks.append(self._make_block(spec, attention_index))
            if spec.kind == "attention":
                attention_index += 1
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(base.d_model, base.norm_eps)
        self.apply(self._initialize_weights)
        self._initialize_residual_projections()

    def _make_block(self, spec: LayerSpec, attention_index: int) -> nn.Module:
        config = self.config
        base = config.base
        if spec.kind == "attention":
            if spec.moe:
                return MoEAttentionBlock(
                    base,
                    attention_index,
                    n_experts=config.moe_experts,
                    top_k=config.moe_top_k,
                    expert_ffn_dim=config.moe_expert_ffn_dim,
                )
            return TransformerBlock(base, layer_index=attention_index)
        if spec.kind == "rwkv7":
            if spec.moe:
                return MoERWKV7Block(
                    base,
                    n_experts=config.moe_experts,
                    top_k=config.moe_top_k,
                    expert_ffn_dim=config.moe_expert_ffn_dim,
                )
            return RWKV7Block(
                base.d_model, base.ffn_dim, base.n_heads, base.norm_eps
            )
        return RGLRUBlock(
            base.d_model,
            base.ffn_dim,
            base.n_heads,
            window=config.rglru_window,
            norm_eps=base.norm_eps,
        )

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _initialize_residual_projections(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.config.base.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear) and name.endswith(
                ("output", "down", "down_proj", "out_proj")
            ):
                nn.init.normal_(module.weight, mean=0.0, std=residual_std)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def layer_types(self) -> list[str]:
        return [spec.label for spec in self.config.layer_plan]

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids [batch, sequence] biciminde olmali")
        hidden = self.token_embedding(input_ids)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_norm(hidden)
        return F.linear(hidden, self.token_embedding.weight)
