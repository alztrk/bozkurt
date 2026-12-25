"""Model yapilandirma ve olcek ailesi.

Olcekleme kurali (tum boyutlarda ayni):
- Sozluk boyutu sabit: 16.384 (bayt kimliklari + ozel belirtecler).
- Baslik boyutu (head_dim) sabit: 64; baslik sayisi d_model/64 ile buyur.
- FFN genisligi: 2,75 * d_model (SwiGLU).
- Giris/cikis gommesi paylasimli (tied); dogrusal katmanlarda yanlilik yok.
- Boyutlar d_model, katman sayisi ve baglam uzunlugu ile farklilassir.
  Baglam, parametre sayisiyla orantili buyur (50M'den baslayarak 2048;
  her iki boyut kademesinde ikiye katlanir, en yuksek 8192).
  Baglam uzunlugu parametre sayisini etkilemez; yalnizca hesaplama ve
  egitim bellegini etkiler.

Parametre sayisi analitik hesaplanir ve gercek modelle testlerde
(meta cihazda) butun boyutlarda ve opsiyonel bayrak kombinasyonlarinda
birebir dogrulanir.
"""

from dataclasses import dataclass, replace
from typing import Literal, get_args

QuantScheme = Literal["ternary", "dual5", "asym", "asym2", "sym13", "sym15", "adapt"]
QUANT_SCHEMES = get_args(QuantScheme)

VOCAB_SIZE = 16_384
HEAD_DIM = 64
FFN_RATIO = 2.75  # 11/4; 2.75 * d_model her zaman tam sayidir (d_model 512'nin kati)


def _ffn_dim(d_model: int) -> int:
    return int(d_model * 11 // 4)


@dataclass(frozen=True, slots=True)
class ModelConfig:
    d_model: int
    n_layers: int
    n_heads: int
    ffn_dim: int
    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = 2_048
    rope_base: float = 10_000.0
    norm_eps: float = 1e-5
    # --- Hazirlik alanlari (v0.4; varsayilanlar v0.1 davranisini korur) ---
    n_kv_heads: int | None = None
    n_kv_heads_global: int | None = None
    attention_window_size: int | None = None
    global_layer_interval: int | None = None
    global_rope_base: float | None = None
    # --- Stabilite bayraklari (varsayilan kapali; A/B pilotuyla kararlaştirilir) ---
    qk_norm: bool = False
    sandwich_norm: bool = False
    scale_embedding_by_sqrt_d: bool = False
    # Gomme cikti olcegi: none | sqrt_d (d^0.5) | linear (d^1).
    # Eski bool alan geriye uyumluluk icin korunur (True = sqrt_d).
    embedding_scale: Literal["none", "sqrt_d", "linear"] = "none"
    gated_attention: bool = False
    # --- Konum deseni: kismi RoPE ve NoPE katmanlari ---
    rope_fraction: float = 1.0
    nope_layer_interval: int | None = None
    final_logit_softcap: float | None = None
    gradient_checkpointing: bool = False
    mtp_depth: int = 0
    loop_count: int = 1
    # --- Baglam uzatma (YaRN; varsayilan olceksiz RoPE) ---
    rope_scaling: Literal["none", "yarn"] = "none"
    original_max_seq_len: int | None = None
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    # --- HLT (Hibrit Latent-Ternary) alanlari; varsayilanlar kapali ---
    latent_kv_dim: int | None = None
    latent_rope_dim: int = 32
    ternary_weights: bool = False
    window_backend: Literal["mask", "flex"] = "mask"
    quant_scheme: QuantScheme = "ternary"
    quant_ratio: float = 0.3
    quant_penalty: float = 0.01
    quant_debias: bool = False
    sgf_wells: int = 0
    sgf_window: int = 256
    sgf_anchor: int = 32
    quant_ema: float = 0.0
    quant_ewgs: float = 0.0
    quant_learn_scale: bool = False
    quant_anneal_steps: int = 0
    quant_snap: float = 0.0
    quant_init_lattice: bool = False
    quant_lr_scale: float = 1.0
    subln: bool = False
    # --- Performans bayraklari (varsayilan kapali; Faz 1 olcumleriyle secilir) ---
    fused_rms_norm: bool = False
    rope_cache: bool = False
    # --- Recurrent deney bayraklari (varsayilan kapali) ---
    loop_detach_between: bool = False

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_layers <= 0 or self.n_heads <= 0 or self.ffn_dim <= 0:
            raise ValueError("boyutlar pozitif olmali")
        if self.vocab_size < 260:
            raise ValueError("vocab_size 256 bayt + 4 ozel kimlik icermeli")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model, n_heads ile bolunebilmeli")
        if self.head_dim % 2 != 0:
            raise ValueError("RoPE icin baslik boyutu cift olmali")
        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len pozitif olmali")
        if self.rope_base <= 1.0 or self.norm_eps <= 0.0:
            raise ValueError("rope_base > 1 ve norm_eps > 0 olmali")
        if self.n_kv_heads is not None and (
            self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads != 0
        ):
            raise ValueError("n_kv_heads, n_heads'i bolebilmelidir")
        if self.n_kv_heads_global is not None and (
            self.n_kv_heads_global <= 0 or self.n_heads % self.n_kv_heads_global != 0
        ):
            raise ValueError("n_kv_heads_global, n_heads'i bolebilmelidir")
        if self.attention_window_size is not None and not (
            1 <= self.attention_window_size <= self.max_seq_len
        ):
            raise ValueError("attention_window_size, max_seq_len icinde olmali")
        if self.global_layer_interval is not None:
            if self.attention_window_size is None:
                raise ValueError("global_layer_interval pencere gerektirir")
            if self.global_layer_interval < 2:
                raise ValueError("global_layer_interval en az 2 olmali")
        if self.global_rope_base is not None and self.global_rope_base <= 1.0:
            raise ValueError("global_rope_base 1'den buyuk olmali")
        if not 0.0 <= self.rope_fraction <= 1.0:
            raise ValueError("rope_fraction [0, 1] araliginda olmali")
        if self.nope_layer_interval is not None and self.nope_layer_interval < 2:
            raise ValueError("nope_layer_interval en az 2 olmali")
        if self.final_logit_softcap is not None and self.final_logit_softcap <= 0:
            raise ValueError("final_logit_softcap pozitif olmali")
        if not 0 <= self.mtp_depth <= 8:
            raise ValueError("mtp_depth [0, 8] araliginda olmali")
        if self.loop_count < 1:
            raise ValueError("loop_count en az 1 olmali")
        if self.rope_scaling not in ("none", "yarn"):
            raise ValueError("rope_scaling 'none' veya 'yarn' olmali")
        if self.rope_scaling == "yarn":
            if self.original_max_seq_len is None or self.original_max_seq_len < 1:
                raise ValueError("YaRN icin pozitif original_max_seq_len gerekli")
            if self.original_max_seq_len >= self.max_seq_len:
                raise ValueError("original_max_seq_len, max_seq_len'den kucuk olmali")
            if not (self.yarn_beta_fast > self.yarn_beta_slow > 0):
                raise ValueError("yarn_beta_fast > yarn_beta_slow > 0 olmali")
        if self.latent_kv_dim is not None and self.latent_kv_dim < 1:
            raise ValueError("latent_kv_dim pozitif olmali")
        if self.latent_rope_dim < 2 or self.latent_rope_dim % 2 != 0:
            raise ValueError("latent_rope_dim en az 2 ve cift olmali")
        if self.latent_kv_dim is not None and self.latent_rope_dim > self.head_dim:
            raise ValueError("latent_rope_dim baslik boyutunu asamamali")
        if self.window_backend not in ("mask", "flex"):
            raise ValueError("window_backend 'mask' ya da 'flex' olmali")
        if self.quant_scheme not in QUANT_SCHEMES:
            raise ValueError(f"quant_scheme için geçerli seçenekler: {', '.join(QUANT_SCHEMES)}")
        if not 0.0 < self.quant_ratio < 1.0:
            raise ValueError("quant_ratio (0,1) araliginda olmali")
        if self.quant_penalty < 0.0:
            raise ValueError("quant_penalty negatif olmamali")
        if self.sgf_wells < 0 or self.sgf_window < 1 or self.sgf_anchor < 0:
            raise ValueError("sgf alanlari gecersiz")
        if self.sgf_wells > 0 and self.latent_kv_dim is not None:
            raise ValueError("SGF ve latent KV birlikte kullanilamaz")
        if not 0.0 <= self.quant_ema < 1.0:
            raise ValueError("quant_ema [0,1) araliginda olmali")
        if self.quant_ewgs < 0.0:
            raise ValueError("quant_ewgs negatif olmamali")
        if self.quant_anneal_steps < 0 or self.quant_snap < 0.0:
            raise ValueError("quant_anneal_steps/quant_snap negatif olmamali")
        if self.quant_lr_scale <= 0.0:
            raise ValueError("quant_lr_scale pozitif olmali")
        if self.embedding_scale not in ("none", "sqrt_d", "linear"):
            raise ValueError("embedding_scale 'none', 'sqrt_d' veya 'linear' olmali")
        if self.scale_embedding_by_sqrt_d and self.embedding_scale == "linear":
            raise ValueError(
                "scale_embedding_by_sqrt_d ile embedding_scale='linear' celisiyor"
            )

    @property
    def embedding_scale_exponent(self) -> float | None:
        """Gomme cikti olcegi ussu; None = olcekleme yok.

        `embedding_scale` acik deger tasir; eski `scale_embedding_by_sqrt_d`
        bayragi yalnizca yeni alan 'none' iken sqrt_d anlamina gelir.
        """
        if self.embedding_scale == "sqrt_d":
            return 0.5
        if self.embedding_scale == "linear":
            return 1.0
        return 0.5 if self.scale_embedding_by_sqrt_d else None

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def effective_n_layers(self) -> int:
        """Yinelemeli derinlik: benzersiz bloklar loop_count kez calisir.

        Parametre sayisi benzersiz bloklarla hesaplanir; etkin derinlik
        cache/hesap uzunlugunu belirler (bkz. archive/research/looped-transformer.md).
        """
        return self.n_layers * self.loop_count

    @property
    def effective_n_kv_heads(self) -> int:
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    def is_global_layer(self, layer_index: int) -> bool:
        """Global (tam) dikkat katmani mi? Penceresiz kurulumda hepsi globaldir."""
        if self.attention_window_size is None:
            return True
        if self.global_layer_interval is None:
            return False
        return (layer_index + 1) % self.global_layer_interval == 0

    def layer_n_kv_heads(self, layer_index: int) -> int:
        """Katmanin KV basi sayisi; global override varsa global katmanlar onu kullanir."""
        if self.n_kv_heads_global is not None and self.is_global_layer(layer_index):
            return self.n_kv_heads_global
        return self.effective_n_kv_heads

    def effective_kv_heads(self) -> list[int]:
        """Etkin (loop dahil) her katman icin KV basi sayisi listesi."""
        return [self.layer_n_kv_heads(i % self.n_layers) for i in range(self.effective_n_layers)]

    def layer_window_size(self, layer_index: int) -> int | None:
        """Katmanin dikkat penceresi; global katmanda None (tam dikkat)."""
        return None if self.is_global_layer(layer_index) else self.attention_window_size

    def layer_rope_dim(self, layer_index: int) -> int:
        """Katmanda RoPE uygulanan boyut sayisi; NoPE katmaninda 0."""
        if (
            self.nope_layer_interval is not None
            and (layer_index + 1) % self.nope_layer_interval == 0
        ):
            return 0
        raw = int(self.head_dim * self.rope_fraction)
        return raw - (raw % 2)

    @property
    def rope_scaling_factor(self) -> float:
        if self.rope_scaling == "yarn":
            assert self.original_max_seq_len is not None
            return self.max_seq_len / self.original_max_seq_len
        return 1.0

    def layer_rope_base(self, layer_index: int) -> float:
        """Katmanin RoPE tabani; global katmanlarda global_rope_base (varsa) kullanilir."""
        if self.is_global_layer(layer_index) and self.global_rope_base is not None:
            return self.global_rope_base
        return self.rope_base

    @property
    def parameter_count(self) -> int:
        """Analitik parametre sayisi (paylasimli gomeyle).

        Katman basina: dikkat QKV ((n_heads + 2*n_kv) * head_dim * d) + cikis (d^2)
        + SwiGLU 3*d*ffn_dim + iki RMSNorm (2*d). Ayrica gomme enerji
        vocab*d ve son norm d. n_kv_heads=None iken MHA davranisi korunur.
        """
        extras = 2 * self.d_model  # iki RMSNorm
        if self.qk_norm:
            extras += 2 * self.head_dim  # Q ve K icin baslik-basi RMSNorm agirliklari
        if self.sandwich_norm:
            extras += 2 * self.d_model  # alt katman sonrasi iki ek norm
        if self.gated_attention:
            extras += self.d_model * self.n_heads  # baslik kapisi izdusumu
        if self.subln:
            extras += 2 * self.d_model  # dikkat + FFN oncesi ek RMSNorm'lari
        # Katman basina toplama: KV bas sayisi ve latent yola giris katmana gore degisebilir.
        layers_total = 0
        for i in range(self.n_layers):
            n_kv = self.layer_n_kv_heads(i)
            if self.latent_kv_dim is not None and self.is_global_layer(i):
                attn = (
                    self.d_model**2  # Q
                    + self.d_model * self.latent_kv_dim  # kv_down
                    + self.d_model * n_kv * self.latent_rope_dim  # k_rope proj
                    + self.latent_kv_dim * n_kv * (self.head_dim - self.latent_rope_dim)  # k_up
                    + self.latent_kv_dim * n_kv * self.head_dim  # v_up
                    + self.d_model**2  # cikis
                )
            else:
                attn = (self.n_heads + 2 * n_kv) * self.head_dim * self.d_model + self.d_model**2
            layers_total += attn + 3 * self.d_model * self.ffn_dim + extras
        total = layers_total + self.vocab_size * self.d_model + self.d_model
        total += self.mtp_depth * (self.d_model**2 + self.d_model)  # MTP basliklari
        return total


def _size(d_model: int, n_layers: int, max_seq_len: int) -> ModelConfig:
    return ModelConfig(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=d_model // HEAD_DIM,
        ffn_dim=_ffn_dim(d_model),
        max_seq_len=max_seq_len,
    )


# Hedef boyuta gore secilmis katman sayilari; parametre sayilari hedeften
# en fazla yaklasik %1 sapar (bkz. tests/test_config.py).
# Baglam uzunlugu parametre sayisiyla orantili: 50M/150M -> 2048,
# 300M/500M -> 4096, 750M/1B -> 8192.
MODEL_SIZES: dict[str, ModelConfig] = {
    "50m": _size(d_model=512, n_layers=13, max_seq_len=2048),
    "150m": _size(d_model=768, n_layers=19, max_seq_len=2048),
    "300m": _size(d_model=1024, n_layers=22, max_seq_len=4096),
    "500m": _size(d_model=1280, n_layers=24, max_seq_len=4096),
    "750m": _size(d_model=1536, n_layers=25, max_seq_len=8192),
    "1b": _size(d_model=2048, n_layers=19, max_seq_len=8192),
}

_NOMINAL: dict[str, int] = {
    "50m": 50_000_000,
    "150m": 150_000_000,
    "300m": 300_000_000,
    "500m": 500_000_000,
    "750m": 750_000_000,
    "1b": 1_000_000_000,
}


def get_model_config(name: str) -> ModelConfig:
    """Boyut adindan (orn. '50m', '1b') yapilandirma dondurur."""
    key = name.strip().lower()
    if key not in MODEL_SIZES:
        available = ", ".join(MODEL_SIZES)
        raise ValueError(f"bilinmeyen model boyutu: {name!r} (secenekler: {available})")
    return MODEL_SIZES[key]


def get_hlt_config(
    name: str,
    *,
    ternary: bool = False,
    quant_scheme: QuantScheme = "ternary",
    quant_ratio: float = 0.3,
    quant_penalty: float = 0.01,
    quant_debias: bool = False,
    window_backend: Literal["mask", "flex"] = "flex",
    max_seq_len: int | None = None,
    global_layer_interval: int = 3,
    window_size: int = 512,
    latent_kv_dim: int = 128,
    latent_rope_dim: int = 32,
    n_kv_heads: int = 2,
) -> ModelConfig:
    """Hibrit Latent-Ternary (HLT) preset'i (bkz. archive/research/perfect-structure.md).

    Pencere katmanlari GQA + sliding window, global katmanlar latent KV.
    global_layer_interval=3 ile 13 katmanda 9 pencere + 4 global katman olur.
    """
    base = get_model_config(name)
    if max_seq_len is not None:
        base = replace(base, max_seq_len=max_seq_len)
    return replace(
        base,
        n_kv_heads=n_kv_heads,
        attention_window_size=window_size,
        global_layer_interval=global_layer_interval,
        latent_kv_dim=latent_kv_dim,
        latent_rope_dim=latent_rope_dim,
        ternary_weights=ternary,
        quant_scheme=quant_scheme,
        quant_ratio=quant_ratio,
        quant_penalty=quant_penalty,
        quant_debias=quant_debias,
        window_backend=window_backend,
    )


def get_hybrid_fp_config(
    name: str,
    *,
    window_size: int = 512,
    global_layer_interval: int = 3,
    local_n_kv_heads: int | None = None,
    global_n_kv_heads: int | None = None,
    window_backend: Literal["mask", "flex"] = "flex",
    max_seq_len: int | None = None,
    ternary: bool = False,
    quant_scheme: QuantScheme = "ternary",
    quant_ratio: float = 0.3,
    quant_debias: bool = False,
) -> ModelConfig:
    """Hybrid FP: lokal katmanlar GQA + pencere, global katmanlar tam MHA (latent yok).

    Base ile HLT arasindaki ucuncu mimari adayi (bkz.
    data/notes/base-vs-hlt-comparison.md). Parametre 50M'de 47.789.568.
    """
    base = get_model_config(name)
    if max_seq_len is not None:
        base = replace(base, max_seq_len=max_seq_len)
    # Varsayilanlar boyuta gore: lokal = bas/2, global = tam MHA (50M: 4/8).
    if local_n_kv_heads is None:
        local_n_kv_heads = base.n_heads // 2
    if global_n_kv_heads is None:
        global_n_kv_heads = base.n_heads
    return replace(
        base,
        n_kv_heads=local_n_kv_heads,
        n_kv_heads_global=global_n_kv_heads,
        attention_window_size=window_size,
        global_layer_interval=global_layer_interval,
        latent_kv_dim=None,
        ternary_weights=ternary,
        quant_scheme=quant_scheme,
        quant_ratio=quant_ratio,
        quant_debias=quant_debias,
        window_backend=window_backend,
    )


def get_ternary_config(
    name: str,
    *,
    scheme: str = "asym2",
    quant_ratio: float = 0.2,
    quant_ewgs: float = 1.0,
    quant_learn_scale: bool = False,
    quant_ema: float = 0.9,
    max_seq_len: int | None = None,
) -> ModelConfig:
    """Ternary++ preseti: SubLN + debias + EMA + EWGS ile nicemlenmis base govde.

    Pilotlarda tek basina asym2'nin bedeli kucuktu; bu preset STE
    kararsizligi/churn/bias mitiklerini bir arada acar.
    """
    base = get_model_config(name)
    if max_seq_len is not None:
        base = replace(base, max_seq_len=max_seq_len)
    return replace(
        base,
        ternary_weights=True,
        quant_scheme=scheme,
        quant_ratio=quant_ratio,
        quant_debias=True,
        quant_ema=quant_ema,
        quant_ewgs=quant_ewgs,
        quant_learn_scale=quant_learn_scale,
        subln=True,
    )


def nominal_parameter_count(name: str) -> int:
    """Boyut adinin nominal parametre sayisi (hedef)."""
    return _NOMINAL[name.strip().lower()]
