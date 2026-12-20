"""Ogrenme verimliligi pilot harness'i (GPU, V7 verisi, esit-butce karsilastirma).

Amac: optimizer, LR/scheduler, init/koruma, hedef fonksiyonu ve ornekleme
adaylarini ayni veri, ayni token butcesi ve ayni seed ile karsilastirmak.
Her kosu icin train/val loss, TR/EN BPB, perplexity, throughput, FLOP, tepe
VRAM, gradyan normu, loss spike sayisi ve hedefe ulasmak icin gereken token
raporlanir.

Veri: data/tokenized_v7 altindan her alan icin ilk N shard. Her shard'in son
%10'u (en fazla --val-tokens) dogrulamaya ayrilir; egitim kalan kisimda.
Nihai holdout ve benchmark setleri hiperparametre seciminde KULLANILMAZ.

Kullanim:
  python scripts/learn_eff_pilot.py --suite optimizer_screen --steps 800
  python scripts/learn_eff_pilot.py --suite scheduler --steps 800 --only cosine wsd
  python scripts/learn_eff_pilot.py --variants-json finalists.json --seeds 3
  python scripts/learn_eff_pilot.py --suite sampling --ref-model checkpoints/learn_eff/base.pt

Sonuclar varsayilan olarak checkpoints/learn_eff/results.jsonl dosyasina eklenir.
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.config import ModelConfig, get_hybrid_fp_config, get_model_config  # noqa: E402
from bozkurt.dataset import (  # noqa: E402
    TokenBatcher,
    Vocab,
    fingerprint_of_vocab,
    load_shard,
)
from bozkurt.dataset.btid import TokenShard  # noqa: E402
from bozkurt.dataset.vocab import BOS_ID, EOS_ID, PAD_ID, UNK_ID  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402
from bozkurt.optimizer import (  # noqa: E402
    AdEMAMix,
    Adafactor,
    CautiousAdamW,
    HybridMuonAdamW,
    Lion,
    SCALE,
    ScheduleFreeAdamW,
    ScheduleFreePlus,
    adaptive_gradient_clipping_,
    centralize_gradients_,
    set_native_step,
)

VOCAB_PATH = Path(os.environ.get(
    "BOZKURT_VOCAB", ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"))
DATA_ROOT = Path(os.environ.get(
    "BOZKURT_DATA_ROOT", ROOT / "data" / "tokenized_v7"))
RESULTS_DIR = ROOT / "checkpoints" / "learn_eff"
DEFAULT_DOMAINS = (
    "tr/general", "en/general", "tr/culture", "en/culture", "tr/history",
    "en/history", "tr/math", "en/math", "en/code",
)


# --- Varyant tanimi ------------------------------------------------------------

@dataclass(slots=True)
class Variant:
    name: str
    optimizer: str = "adamw"
    lr: float = 3e-4
    muon_lr: float = 0.02
    ns_mode: str = "quintic"
    ns_steps: int = 5
    row_norm: bool = True
    batched_ns: bool = False
    adamw_foreach: bool = False
    betas: tuple[float, float] = (0.9, 0.999)
    beta3: float = 0.9999
    alpha: float = 1.0
    weight_decay: float = 0.01
    schedule: str = "cosine"
    warmup_frac: float = 0.05
    min_lr_ratio: float = 0.1
    grad_clip: float | None = 1.0
    grad_centralize: bool = False
    agc_clip: float | None = None
    init: str = "default"
    qk_norm: bool = False
    sandwich_norm: bool = False
    subln: bool = False
    scale_embedding: bool = False
    embed_scale_exp: float | None = None
    objective: str = "ce"
    ce_fp32: bool = True
    z_loss: float = 0.0
    focal_gamma: float = 0.0
    loss_weight_power: float = 0.0
    selective_backprop: float = 1.0
    self_paced: bool = False
    mtp_depth: int = 0
    mtp_weight: float = 0.0
    embed_lr_scale: float = 1.0
    tr_share: float | None = None
    doc_difficulty_alpha: float | None = None
    seq_curriculum: str | None = None
    grad_accum: int = 1
    inner_momentum: float = 0.0
    sf_beta1: float = 0.9
    sf_beta1_max: float = 0.965
    sf_anneal_steps: int = 0
    c_warmup: int = 0
    polyak_beta: float = 0.0
    warmup_steps: int | None = None
    freeze_layers_frac: float = 0.0
    freeze_until_frac: float = 0.0
    steps: int | None = None
    batch: int | None = None
    notes: str = ""

    def signature(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k not in ("name", "notes")}


def V(name: str, **kwargs) -> Variant:
    return Variant(name=name, **kwargs)


# --- Hazir deney setleri --------------------------------------------------------

def suite_variants(name: str) -> list[Variant]:
    if name == "smoke":
        return [
            V("adamw", optimizer="adamw", lr=3e-4),
            V("normuon", optimizer="normuon", muon_lr=0.02, lr=3e-4),
        ]
    if name == "smoke_features":
        return [
            V("sf", optimizer="schedulefree", lr=1e-3, schedule="constant"),
            V("lion", optimizer="lion", lr=1e-4),
            V("adafactor", optimizer="adafactor", lr=3e-4),
            V("ademamix", optimizer="ademamix", lr=3e-4),
            V("cautious", optimizer="cautious", lr=3e-4),
            V("muon_plain", optimizer="muon", muon_lr=0.02, lr=3e-4),
            V("zloss", z_loss=1e-2),
            V("focal", focal_gamma=1.0),
            V("selective", selective_backprop=0.5),
            V("selfpaced", self_paced=True),
            V("mtp1", mtp_depth=1, mtp_weight=0.3),
            V("trshare", tr_share=0.7),
            V("curriculum", seq_curriculum="128,256"),
            V("accum", grad_accum=2),
            V("freeze", freeze_layers_frac=0.5, freeze_until_frac=0.5),
            V("orth", init="orthogonal"),
            V("qk", qk_norm=True),
        ]
    if name == "optimizer_screen":
        out = []
        for lr in (1e-4, 3e-4, 1e-3):
            out.append(V(f"adamw@{lr:g}", optimizer="adamw", lr=lr))
        for lr in (3e-5, 1e-4, 3e-4):
            out.append(V(f"lion@{lr:g}", optimizer="lion", lr=lr))
        for lr in (3e-4, 1e-3):
            out.append(V(f"adafactor@{lr:g}", optimizer="adafactor", lr=lr))
            out.append(V(f"cautious@{lr:g}", optimizer="cautious", lr=lr))
            out.append(V(f"schedulefree@{lr:g}", optimizer="schedulefree", lr=lr,
                         schedule="constant"))
            out.append(V(f"ademamix@{lr:g}", optimizer="ademamix", lr=lr))
        for mlr in (0.005, 0.02, 0.05):
            out.append(V(f"normuon@{mlr:g}", optimizer="normuon", muon_lr=mlr,
                         lr=3e-4))
        out.append(V("muon_plain@0.02", optimizer="muon", muon_lr=0.02, lr=3e-4))
        return out
    if name == "lr_extend":
        return [
            V("adamw@0.002", optimizer="adamw", lr=2e-3),
            V("adamw@0.003", optimizer="adamw", lr=3e-3),
            V("normuon@0.002c", optimizer="normuon", muon_lr=0.002,
              ns_mode="cubic", lr=3e-4),
            V("normuon@0.005c", optimizer="normuon", muon_lr=0.005,
              ns_mode="cubic", lr=3e-4),
            V("normuon@0.01c", optimizer="normuon", muon_lr=0.01,
              ns_mode="cubic", lr=3e-4),
            V("normuon@0.005_fast", optimizer="normuon", muon_lr=0.005,
              batched_ns=True, adamw_foreach=True, lr=3e-4),
            V("muon@0.005", optimizer="muon", muon_lr=0.005, lr=3e-4),
            V("lion@6e-05", optimizer="lion", lr=6e-5),
            V("cautious@0.001", optimizer="cautious", lr=1e-3),
            V("schedulefree@0.001", optimizer="schedulefree", lr=1e-3,
              schedule="constant"),
            V("ademamix@0.001", optimizer="ademamix", lr=1e-3),
        ]
    if name == "equal_wall":
        # Butce: NorMuon@0.002 600 adim = 137 s (lr_extend olcumu). Adim sayilari
        # olculen tok/sn ile 137 s'ye kalibre edildi; gercek duvar suresi
        # GPU yukune gore sapar ve raporda oldugu gibi gorunur.
        return [
            V("eqwall_adamw@0.001", optimizer="adamw", lr=1e-3, steps=1840),
            V("eqwall_schedulefree@0.001", optimizer="schedulefree", lr=1e-3,
              schedule="constant", steps=1930),
            V("eqwall_cautious@0.001", optimizer="cautious", lr=1e-3, steps=1740),
            V("eqwall_adafactor@0.0003", optimizer="adafactor", lr=3e-4, steps=1360),
            V("eqwall_lion@0.0001", optimizer="lion", lr=1e-4, steps=2100),
            V("eqwall_ademamix@0.0003", optimizer="ademamix", lr=3e-4, steps=1900),
            V("eqwall_muon_plain@0.005", optimizer="muon", muon_lr=0.005, steps=640),
        ]
    if name == "ns_budget":
        # NS, 50M'de model adımının ~%80'i kadar FLOP harcıyor; az iterasyon
        # kaliteyi koruyorsa eşit-duvar tablosu değişebilir.
        return [
            V("ns5_cubic", optimizer="normuon", muon_lr=0.002, ns_mode="cubic",
              ns_steps=5),
            V("ns4_cubic", optimizer="normuon", muon_lr=0.002, ns_mode="cubic",
              ns_steps=4),
            V("ns3_cubic", optimizer="normuon", muon_lr=0.002, ns_mode="cubic",
              ns_steps=3),
            V("ns2_cubic", optimizer="normuon", muon_lr=0.002, ns_mode="cubic",
              ns_steps=2),
            V("ns3_quintic", optimizer="normuon", muon_lr=0.002, ns_mode="quintic",
              ns_steps=3),
        ]
    if name == "stability_combo":
        return [
            V("cm_scale_kaiming", optimizer="adamw", lr=1e-3,
              scale_embedding=True, init="kaiming"),
            V("cm_scale_qk", optimizer="adamw", lr=1e-3,
              scale_embedding=True, qk_norm=True),
            V("cm_scale_orth", optimizer="adamw", lr=1e-3,
              scale_embedding=True, init="orthogonal"),
            V("cm_kaiming_qk", optimizer="adamw", lr=1e-3,
              init="kaiming", qk_norm=True),
            V("cm_scale_kaiming_qk", optimizer="adamw", lr=1e-3,
              scale_embedding=True, init="kaiming", qk_norm=True),
            V("cm_residual_x0.5", optimizer="adamw", lr=1e-3, init="residual_0.5"),
            V("cm_residual_x2", optimizer="adamw", lr=1e-3, init="residual_2.0"),
        ]
    if name == "scheduler":
        out = [
            V("cosine", schedule="cosine"),
            V("constant", schedule="constant"),
            V("linear", schedule="linear"),
            V("wsd", schedule="wsd"),
            V("inv_sqrt", schedule="inv_sqrt"),
            V("onecycle", schedule="onecycle"),
            V("warmup0", schedule="cosine", warmup_frac=0.0),
            V("warmup2", schedule="cosine", warmup_frac=0.02),
            V("warmup10", schedule="cosine", warmup_frac=0.10),
            V("minlr0", schedule="cosine", min_lr_ratio=0.0),
            V("minlr30", schedule="cosine", min_lr_ratio=0.3),
        ]
        return out
    if name == "stability":
        return [
            V("base"),
            V("qk_norm", qk_norm=True),
            V("sandwich_norm", sandwich_norm=True),
            V("subln", subln=True),
            V("scale_embed", scale_embedding=True),
            V("init_orthogonal", init="orthogonal"),
            V("init_xavier", init="xavier"),
            V("init_kaiming", init="kaiming"),
            V("residual_x0.5", init="residual_0.5"),
            V("residual_x2", init="residual_2.0"),
            V("clip0.5", grad_clip=0.5),
            V("clip2", grad_clip=2.0),
            V("no_clip", grad_clip=None),
            V("grad_centralize", grad_centralize=True),
            V("agc0.01", agc_clip=0.01),
        ]
    if name == "objective":
        return [
            V("ce"),
            V("zloss1e-4", z_loss=1e-4),
            V("zloss1e-2", z_loss=1e-2),
            V("focal0.5", focal_gamma=0.5),
            V("focal2", focal_gamma=2.0),
            V("hard_weight0.5", loss_weight_power=0.5),
            V("hard_weight1", loss_weight_power=1.0),
            V("selective50", selective_backprop=0.5),
            V("self_paced", self_paced=True),
            V("mtp1", mtp_depth=1, mtp_weight=0.3),
            V("mtp2", mtp_depth=2, mtp_weight=0.3),
        ]
    if name == "sampling":
        return [
            V("docs_uniform", doc_difficulty_alpha=0.0),
            V("difficulty_a1", doc_difficulty_alpha=1.0),
            V("difficulty_a2", doc_difficulty_alpha=2.0),
            V("anti_curriculum", doc_difficulty_alpha=-1.0),
            V("tr_share30", tr_share=0.30),
            V("tr_share50", tr_share=0.50),
            V("tr_share70", tr_share=0.70),
        ]
    if name == "efficiency":
        return [
            V("base"),
            V("grad_accum2", grad_accum=2),
            V("seq_curriculum_128_256", seq_curriculum="128,256"),
            V("seq_curriculum_64_128_256", seq_curriculum="64,128,256"),
            V("freeze_early", freeze_layers_frac=0.5, freeze_until_frac=0.25),
        ]
    if name == "lr_embed":
        return [
            V("embed_lr1", embed_lr_scale=1.0),
            V("embed_lr0.3", embed_lr_scale=0.3),
            V("embed_lr3", embed_lr_scale=3.0),
        ]
    raise SystemExit(f"bilinmeyen suite: {name}")


# --- Veri -----------------------------------------------------------------------

@dataclass
class PilotData:
    vocab: Vocab
    bytes_lut: np.ndarray
    train_shards: list[TokenShard]
    val_shards: dict[str, list[TokenShard]]
    shard_language: dict[int, str]
    total_train_tokens: int


def byte_lookup(vocab: Vocab, vocab_size: int) -> np.ndarray:
    table = np.zeros(vocab_size, dtype=np.int64)
    for token_id in range(vocab_size):
        table[token_id] = len(vocab.decode_bytes([token_id]))
    table[BOS_ID] = 0
    table[PAD_ID] = 0
    table[EOS_ID] = 0
    table[UNK_ID] = 1
    return table


def load_pilot_data(args: argparse.Namespace) -> PilotData:
    vocab = Vocab.load(VOCAB_PATH)
    fingerprint = fingerprint_of_vocab(VOCAB_PATH)
    train_shards: list[TokenShard] = []
    val_shards: dict[str, list[TokenShard]] = {"tr": [], "en": []}
    domain_paths: list[Path] = []
    for domain in args.domains:
        paths = sorted((DATA_ROOT / domain).glob("*.btok"))[: args.shards_per_domain]
        if len(paths) < args.shards_per_domain:
            raise SystemExit(f"{domain}: {args.shards_per_domain} shard yok")
        domain_paths.extend(paths)
    for path in domain_paths:
        shard = load_shard(path, expected_fingerprint=fingerprint)
        language = "tr" if "\\tr\\" in str(path) or "/tr/" in str(path) else "en"
        take = min(args.val_tokens, max(0, len(shard) // 4))
        if take < args.seq + 1:
            # Cok kisa shard (orn. tr/math): dogrulamayi butun shard'la sinirla.
            take = min(args.val_tokens, max(0, len(shard) - args.seq - 1))
        if take < args.seq + 1:
            train_shards.append(shard)
            continue
        train_shards.append(
            TokenShard(shard.path, shard.tokens[: len(shard) - take],
                       shard.vocab_size, shard.fingerprint)
        )
        val_shards[language].append(
            TokenShard(shard.path, shard.tokens[len(shard) - take:],
                       shard.vocab_size, shard.fingerprint)
        )
    total = sum(len(shard) for shard in train_shards)
    return PilotData(
        vocab=vocab,
        bytes_lut=byte_lookup(vocab, vocab.total_size),
        train_shards=train_shards,
        val_shards=val_shards,
        shard_language={},
        total_train_tokens=total,
    )


# --- FLOP tahmini ---------------------------------------------------------------

def causal_pairs(seq_len: int, window: int | None) -> int:
    if window is None or window >= seq_len:
        return seq_len * (seq_len + 1) // 2
    return window * (window + 1) // 2 + (seq_len - window) * window


def estimate_flops_per_step(cfg: ModelConfig, seq_len: int, batch: int) -> float:
    tokens = seq_len * batch
    flops = 6.0 * cfg.parameter_count * tokens
    trunk = cfg.parameter_count - cfg.vocab_size * cfg.d_model - cfg.d_model
    flops += 6.0 * trunk * tokens * (cfg.loop_count - 1)
    attn = 0.0
    for layer in range(cfg.n_layers):
        pairs = causal_pairs(seq_len, cfg.layer_window_size(layer))
        attn += 12.0 * pairs * cfg.d_model
    return flops + attn * cfg.loop_count


def newton_schulz_flops(model: CausalTransformer, iterations: int = 5) -> float:
    """Muon/NorMuon NS adiminin ek FLOP'u (esit-FLOP muhasebesi icin).

    Her 2B matris icin bir NS iterasyonu ~2*m*n*min(m,n) + min(m,n)^3 MAC;
    flop = 2 x MAC. Gomme/head ve 1B parametreler AdamW grubunda oldugu icin
    hesaba katilmaz.
    """
    embed_id = id(model.token_embedding.weight)
    total_macs = 0.0
    for p in model.parameters():
        if p.ndim != 2 or id(p) == embed_id:
            continue
        m, n = p.shape
        small = min(m, n)
        total_macs += 2.0 * m * n * small + small**3
    return 2.0 * iterations * total_macs


def make_autocast_ctx(args):
    """bf16 (Ampere+) veya fp16 (T4 gibi Turing) otomatik karisik hassasiyet."""
    dtype = (torch.float16 if getattr(args, "autocast", "bf16") == "fp16"
             else torch.bfloat16)
    return lambda: torch.autocast("cuda", dtype=dtype)


# --- LR programi ----------------------------------------------------------------

def lr_at(step: int, steps: int, base_lr: float, warmup: int,
          schedule: str, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    progress = min(max(progress, 0.0), 1.0)
    floor = base_lr * min_ratio
    if schedule == "cosine":
        return floor + (base_lr - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
    if schedule == "constant":
        return base_lr
    if schedule == "linear":
        return base_lr + (floor - base_lr) * progress
    if schedule == "wsd":
        if progress < 0.8:
            return base_lr
        decay = (progress - 0.8) / 0.2
        return floor + (base_lr - floor) * 0.5 * (1.0 + math.cos(math.pi * decay))
    if schedule == "inv_sqrt":
        return base_lr / math.sqrt(max(1.0, (step + 1) / max(1, warmup)))
    if schedule == "onecycle":
        if progress < 0.3:
            return base_lr * (0.1 + 0.9 * progress / 0.3)
        tail = (progress - 0.3) / 0.7
        return floor + (base_lr - floor) * 0.5 * (1.0 + math.cos(math.pi * tail))
    raise ValueError(f"bilinmeyen schedule: {schedule}")


# --- Optimizer kurulumu ---------------------------------------------------------

def split_param_groups(model: CausalTransformer):
    embed_id = id(model.token_embedding.weight)
    matrix, embed, nowd = [], [], []
    for name, param in model.named_parameters():
        if param.ndim < 2:
            nowd.append(param)
        elif id(param) == embed_id or name.endswith("token_embedding.weight"):
            embed.append(param)
        else:
            matrix.append(param)
    return matrix, embed, nowd


def build_optimizer(variant: Variant, model: CausalTransformer):
    matrix, embed, nowd = split_param_groups(model)
    opt_name = variant.optimizer
    if opt_name in ("normuon", "muon"):
        optimizer = HybridMuonAdamW(
            [
                {"params": matrix, "use_muon": True, "lr": variant.muon_lr,
                 "batched_ns": variant.batched_ns, "ns_steps": variant.ns_steps},
                {"params": embed, "use_muon": False, "lr": variant.lr,
                 "adamw_foreach": variant.adamw_foreach},
                {"params": nowd, "use_muon": False, "lr": variant.lr,
                 "weight_decay": 0.0, "adamw_foreach": variant.adamw_foreach},
            ],
            lr=variant.lr,
            betas=variant.betas,
            weight_decay=variant.weight_decay,
            ns_mode=variant.ns_mode,
            row_norm=variant.row_norm,
        )
        scales = [variant.muon_lr / variant.lr, 1.0, 1.0]
    elif opt_name == "adamw":
        groups = [{"params": matrix, "lr": variant.lr}]
        if embed:
            groups.append({"params": embed, "lr": variant.lr * variant.embed_lr_scale})
        if nowd:
            groups.append({"params": nowd, "lr": variant.lr,
                           "weight_decay": 0.0})
        optimizer = torch.optim.AdamW(
            groups, lr=variant.lr, betas=variant.betas,
            weight_decay=variant.weight_decay,
            fused=torch.cuda.is_available(),
        )
        scales = [1.0] * len(groups)
    elif opt_name == "lion":
        optimizer = Lion(model.parameters(), lr=variant.lr, betas=variant.betas,
                         weight_decay=variant.weight_decay)
        scales = [1.0]
    elif opt_name == "cautious":
        optimizer = CautiousAdamW(model.parameters(), lr=variant.lr,
                                  betas=variant.betas,
                                  weight_decay=variant.weight_decay)
        scales = [1.0]
    elif opt_name == "adafactor":
        optimizer = Adafactor(model.parameters(), lr=variant.lr,
                              weight_decay=variant.weight_decay,
                              relative_step=False)
        scales = [1.0]
    elif opt_name == "ademamix":
        optimizer = AdEMAMix(model.parameters(), lr=variant.lr,
                             betas=(variant.betas[0], variant.betas[1], variant.beta3),
                             alpha=variant.alpha,
                             weight_decay=variant.weight_decay)
        scales = [1.0]
    elif opt_name == "schedulefree":
        optimizer = ScheduleFreeAdamW(model.parameters(), lr=variant.lr,
                                      betas=variant.betas,
                                      weight_decay=variant.weight_decay,
                                      inner_momentum=variant.inner_momentum)
        scales = [1.0]
    elif opt_name == "schedulefree_plus":
        optimizer = ScheduleFreePlus(
            model.parameters(), lr=variant.lr, betas=variant.betas,
            sf_beta1=variant.sf_beta1, weight_decay=variant.weight_decay,
            c_warmup=variant.c_warmup, polyak_beta=variant.polyak_beta,
            sf_beta1_anneal_steps=variant.sf_anneal_steps,
            sf_beta1_max=variant.sf_beta1_max)
        scales = [1.0]
    elif opt_name == "scale":
        groups = [{"params": matrix, "role": "main", "col_dim": 1}]
        if embed:
            groups.append({"params": embed, "role": "main", "col_dim": 0,
                           "weight_decay": 0.0})
        if nowd:
            groups.append({"params": nowd, "role": "oned",
                           "weight_decay": 0.0})
        optimizer = SCALE(
            groups, lr=variant.lr, momentum=variant.betas[0],
            betas=variant.betas, weight_decay=variant.weight_decay,
            adam_lr=variant.lr,
        )
        scales = [1.0] * len(groups)
    else:
        raise ValueError(f"bilinmeyen optimizer: {opt_name}")
    for group, scale in zip(optimizer.param_groups, scales):
        group["_lr_scale"] = scale
    return optimizer


# --- Init varyantlari -----------------------------------------------------------

def apply_embed_scale(model: CausalTransformer, exponent: float) -> None:
    """Gomme CIKTISINI d**exponent ile olcekle; tied cikti basligi degismez."""
    factor = float(model.config.d_model) ** exponent
    model.token_embedding.register_forward_hook(
        lambda _module, _inputs, output: output * factor)


def apply_init(model: CausalTransformer, variant: str) -> None:
    if variant == "default":
        return
    if variant in ("orthogonal", "xavier", "kaiming"):
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                if variant == "orthogonal":
                    torch.nn.init.orthogonal_(module.weight)
                elif variant == "xavier":
                    torch.nn.init.xavier_uniform_(module.weight)
                else:
                    torch.nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
        return
    if variant.startswith("residual_"):
        factor = float(variant.split("_", 1)[1])
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name.endswith("out_proj.weight") or name.endswith("down_proj.weight"):
                    param.mul_(factor)
        return
    raise ValueError(f"bilinmeyen init: {variant}")


# --- Kayip fonksiyonlari ---------------------------------------------------------

def _hidden_ce_chunks(hidden, embedding_weight, targets, softcap, chunk_tokens,
                      need_lse: bool = False, ce_fp32: bool = True):
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_t = targets.reshape(-1)
    for start in range(0, flat_t.shape[0], chunk_tokens):
        end = start + chunk_tokens
        h = flat_h[start:end]
        t = flat_t[start:end]
        logits = F.linear(h, embedding_weight)
        if softcap is not None:
            logits = softcap * torch.tanh(logits / softcap)
        if ce_fp32:
            logits = logits.float()
        # ce_fp32=False: bf16 logits dogrudan CE'ye verilir; CE icte fp32
        # birikim yapar ve buyuk logits tensorsunun fp32 kopyasi olusmaz.
        ce = F.cross_entropy(logits, t, reduction="none")
        # lse yalnizca z-loss istenirse hesaplanir (tam sozluk uzerinde pahali).
        lse = torch.logsumexp(logits, dim=-1) if need_lse else None
        yield ce, lse


def compute_loss(model: CausalTransformer, inputs, targets, variant: Variant,
                 step: int, steps: int) -> torch.Tensor:
    hidden = model.hidden_states(inputs)
    embedding_weight = model.token_embedding.weight
    softcap = model.config.final_logit_softcap
    loss_sum = hidden.new_zeros(())
    weight_sum = hidden.new_zeros(())
    z_sum = hidden.new_zeros(())
    chunks = 0
    for ce, lse in _hidden_ce_chunks(hidden, embedding_weight, targets, softcap,
                                    4096, need_lse=variant.z_loss > 0.0,
                                    ce_fp32=variant.ce_fp32):
        weight = torch.ones_like(ce)
        if variant.focal_gamma > 0.0:
            prob = torch.exp(-ce.detach())
            weight = weight * (1.0 - prob).clamp_min(1e-6) ** variant.focal_gamma
        if variant.loss_weight_power > 0.0:
            mean = ce.detach().mean().clamp_min(1e-6)
            weight = weight * (ce.detach() / mean).clamp(0.05, 20.0) ** variant.loss_weight_power
        if variant.selective_backprop < 1.0:
            keep = max(1, int(ce.numel() * variant.selective_backprop))
            threshold = torch.topk(ce.detach(), keep).values[-1]
            mask = (ce.detach() >= threshold).to(ce.dtype)
            weight = weight * mask * (ce.numel() / keep)
        if variant.self_paced:
            # Kolaydan zora: esik 2 -> 8 nata dogrusal buyur.
            threshold = 2.0 + 6.0 * min(1.0, step / max(1, steps))
            weight = weight * torch.sigmoid((threshold - ce.detach()) / 0.5)
        loss_sum = loss_sum + (weight * ce).sum()
        weight_sum = weight_sum + weight.sum()
        if variant.z_loss > 0.0:
            z_sum = z_sum + (lse**2).mean()
            chunks += 1
    loss = loss_sum / weight_sum.clamp_min(1.0)
    if variant.z_loss > 0.0 and chunks > 0:
        loss = loss + variant.z_loss * z_sum / chunks
    if variant.mtp_depth > 0 and variant.mtp_weight > 0.0:
        aux = []
        for head_index, head in enumerate(model.mtp_heads):
            future = head(hidden, embedding_weight)
            if softcap is not None:
                future = softcap * torch.tanh(future / softcap)
            shift = head_index + 1
            if future.shape[1] > shift:
                aux.append(F.cross_entropy(
                    future[:, :-shift].float().reshape(-1, future.shape[-1]),
                    targets[:, shift:].reshape(-1),
                ))
        if aux:
            loss = loss + variant.mtp_weight * torch.stack(aux).mean()
    return loss


# --- Gradyan gurultu olcegi / kritik batch boyu ----------------------------------

def measure_gradient_noise_scale(model: CausalTransformer, variant: Variant,
                                 batcher, autocast_ctx,
                                 micro_batches: int = 16) -> dict:
    """Gradyan gurultu olcegi (McCandlish et al. 2018) tek gecisste.

    Her mikro-batch (b token) gradyani g_i; G = ort(g_i);
    tr(Sigma) ~ (sum |g_i|^2 - m|G|^2) / (m-1); B_noise ~ b * tr(Sigma)/|G|^2.
    B_noise, basit SGD'de kritik batch boyunun tahminidir. Ayni hesapla
    gradyan normu da raporlanir.
    """
    model.train()
    sums: dict[str, torch.Tensor] = {}
    squares: dict[str, torch.Tensor] = {}
    per_micro_tokens = 0
    for _ in range(micro_batches):
        inputs, targets = batcher.next_batch()
        inputs = inputs.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        per_micro_tokens = inputs.numel()
        model.zero_grad(set_to_none=True)
        with autocast_ctx():
            loss = compute_loss(model, inputs, targets, variant, 0, 1)
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            sums[name] = sums.get(name, torch.zeros_like(g)) + g
            squares[name] = squares.get(name, torch.zeros_like(g)) + g.square()
    model.zero_grad(set_to_none=True)
    m = float(micro_batches)
    grad_sq = sum(float((s / m).square().sum()) for s in sums.values())
    trace = sum(float(((q - s.square() / m) / (m - 1.0)).sum())
                for s, q in zip(sums.values(), squares.values()))
    noise_scale = per_micro_tokens * trace / max(grad_sq, 1e-30)
    return {
        "grad_norm": round(math.sqrt(grad_sq), 4),
        "grad_noise_scale_tokens": round(noise_scale, 1),
        "critical_batch_size_tokens": round(noise_scale, 1),
        "micro_batch_tokens": per_micro_tokens,
        "micro_batches": micro_batches,
    }


def run_noise_scale(data: PilotData, args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = replace(get_model_config(args.model_size),
                  max_seq_len=max(2048, args.seq), fused_rms_norm=True,
                  rope_cache=True)
    model = CausalTransformer(cfg).cuda()
    variant = Variant("noise_scale")
    autocast_ctx = make_autocast_ctx(args)
    micro_batcher = TokenBatcher(data.train_shards, args.seq, 1, mode="stream",
                                 seed=args.seed)
    at_init = measure_gradient_noise_scale(model, variant, micro_batcher,
                                          autocast_ctx)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01,
                                  fused=True)
    train_batcher = TokenBatcher(data.train_shards, args.seq, args.batch,
                                 mode="stream", seed=args.seed)
    for _step in range(args.noise_warmup):
        inputs, targets = train_batcher.next_batch()
        inputs = inputs.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx():
            loss = compute_loss(model, inputs, targets, variant, 0, 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    micro_batcher.reset(args.seed + 1)
    after = measure_gradient_noise_scale(model, variant, micro_batcher,
                                        autocast_ctx)
    del model, optimizer
    torch.cuda.empty_cache()
    return {"event": "noise_scale", "model_size": args.model_size,
            "seq": args.seq, "warmup_steps": args.noise_warmup,
            "at_init": at_init, "after_warmup": after,
            "tokens_at_measure": args.noise_warmup * args.batch * args.seq}


# --- Degerlendirme --------------------------------------------------------------

@torch.no_grad()
def evaluate(model: CausalTransformer, shards: list[TokenShard], seq_len: int,
             batch: int, batches: int, seed: int, bytes_lut: np.ndarray,
             autocast_ctx) -> tuple[float, float, int]:
    """(ortalama nat/token, BPB, degerlendirilen token)."""
    if not shards:
        return float("nan"), float("nan"), 0
    model.eval()
    batcher = TokenBatcher(shards, seq_len, batch, mode="stream", seed=seed)
    total_nats = 0.0
    total_tokens = 0
    text_nats = 0.0
    text_bytes = 0
    for _ in range(batches):
        inputs, targets = batcher.next_batch()
        inputs = inputs.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        with autocast_ctx():
            logits = model(inputs)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                            targets.reshape(-1), reduction="none")
        total_nats += float(ce.sum())
        total_tokens += targets.numel()
        byte_counts = bytes_lut[targets.cpu().numpy()]
        text_mask = byte_counts > 0
        text_nats += float(ce.view(targets.shape)[torch.from_numpy(text_mask).cuda()].sum())
        text_bytes += int(byte_counts[text_mask].sum())
    model.train()
    return (total_nats / max(total_tokens, 1),
            text_nats / max(text_bytes, 1) / math.log(2.0), total_tokens)


# --- Zorluk agirlikli pencere ornekleyici ---------------------------------------
#
# V7 BTID shard'lari dokuman hizali degildir (BOS/EOS sayisi uyusmaz); bu
# yuzden dokuman-seviyesi ornekleme yerine sabit bir pencere havuzu kurulur:
# her shard'dan oransal sayida (offset, seq) penceresi secilir, referans
# modelle CE'si olculur, egitimde agirlik (CE - min)^alpha ile orneklenir.

def build_window_pool(shards: list[TokenShard], seq_len: int,
                      max_windows: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    spans = [max(0, len(s) - seq_len - 1) for s in shards]
    total = sum(spans)
    if total <= 0:
        raise ValueError("pencere havuzu icin yeterli token yok")
    windows: list[tuple[int, int]] = []
    for shard_index, span in enumerate(spans):
        count = int(round(max_windows * span / total))
        for _ in range(count):
            windows.append((shard_index, int(rng.integers(0, span))))
    return windows


@torch.no_grad()
def score_windows(model: CausalTransformer, shards: list[TokenShard],
                  windows: list[tuple[int, int]], seq_len: int,
                  autocast_ctx, batch: int = 32) -> np.ndarray:
    """Pencere basina ortalama CE (yalnizca ornekleme agirligi icin)."""
    model.eval()
    scores = np.empty(len(windows), dtype=np.float64)
    for start in range(0, len(windows), batch):
        chunk = windows[start:start + batch]
        rows = np.stack([np.asarray(shards[s].tokens[o:o + seq_len + 1])
                         for s, o in chunk])
        inputs = torch.from_numpy(rows[:, :-1].astype(np.int64)).cuda()
        targets = torch.from_numpy(rows[:, 1:].astype(np.int64)).cuda()
        with autocast_ctx():
            logits = model(inputs)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                            targets.reshape(-1), reduction="none")
        scores[start:start + len(chunk)] = (
            ce.view(targets.shape).mean(dim=1).cpu().numpy())
    model.train()
    return scores


class DifficultyWindowBatcher:
    """Pencere zorluguna gore agirlikli ornekleyici (alpha=0 uniform kontrol).

    Ayni seed ayni diziyi verir; skorlar yalniz egitim shard'larindan gelir.
    """

    def __init__(self, shards: list[TokenShard], windows: list[tuple[int, int]],
                 scores: np.ndarray, seq_len: int, batch_size: int, alpha: float,
                 seed: int) -> None:
        values = np.asarray(scores, dtype=np.float64)
        if alpha == 0.0:
            weights = np.ones_like(values)
        else:
            shifted = values - values.min() + 1e-3
            weights = shifted ** alpha
        self.weights = weights / weights.sum()
        self.shards = shards
        self.windows = windows
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def next_batch(self):
        picks = self.rng.choice(len(self.windows), size=self.batch_size,
                                p=self.weights)
        rows = [np.asarray(self.shards[self.windows[i][0]].tokens[
            self.windows[i][1]: self.windows[i][1] + self.seq_len + 1]).copy()
            for i in picks]
        stacked = np.stack(rows)
        return (torch.from_numpy(stacked[:, :-1].astype(np.int64)),
                torch.from_numpy(stacked[:, 1:].astype(np.int64)))


# --- Tek kosu -------------------------------------------------------------------

def run_variant(variant: Variant, data: PilotData, args: argparse.Namespace,
                seed: int, difficulty_pool=None) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    stage_seqs = (
        [int(x) for x in variant.seq_curriculum.split(",")]
        if variant.seq_curriculum else [args.seq])
    max_needed_seq = max(
        [args.seq, *stage_seqs, *(args.eval_seqs or [])])
    if args.arch == "hybrid_fp":
        cfg = get_hybrid_fp_config(args.model_size, window_size=512,
                                   global_layer_interval=3,
                                   window_backend="mask",
                                   max_seq_len=max(2048, args.seq))
    else:
        cfg = get_model_config(args.model_size)
    cfg = replace(
        cfg,
        max_seq_len=max(cfg.max_seq_len, max_needed_seq),
        qk_norm=variant.qk_norm,
        sandwich_norm=variant.sandwich_norm,
        subln=variant.subln,
        scale_embedding_by_sqrt_d=(
            variant.scale_embedding and variant.embed_scale_exp is None),
        mtp_depth=variant.mtp_depth,
        fused_rms_norm=True,
        rope_cache=True,
    )
    model = CausalTransformer(cfg).cuda()
    apply_init(model, variant.init)
    if variant.embed_scale_exp is not None:
        # Yalniz gomme CIKTISI olceklenir; tied cikti basligi (agirlik)
        # dokunulmaz kalir. d**0,5 mevcut bayrakla ayni islevi verir.
        apply_embed_scale(model, variant.embed_scale_exp)
    optimizer = build_optimizer(variant, model)

    if variant.freeze_layers_frac > 0:
        layers = list(model.blocks)
        frozen = layers[: max(1, int(len(layers) * variant.freeze_layers_frac))]
        frozen_params = [p for block in frozen for p in block.parameters()]
    else:
        frozen_params = []

    seq_len = args.seq
    batch = variant.batch if variant.batch is not None else args.batch
    stages = stage_seqs
    shard_weights = None
    if variant.tr_share is not None:
        tr_tokens = sum(len(s) for s in data.train_shards
                        if "\\tr\\" in str(s.path) or "/tr/" in str(s.path))
        en_tokens = data.total_train_tokens - tr_tokens
        target = variant.tr_share
        w_tr = (target / max(1e-6, 1 - target)) * (en_tokens / max(1, tr_tokens))
        shard_weights = [
            w_tr if ("\\tr\\" in str(s.path) or "/tr/" in str(s.path)) else 1.0
            for s in data.train_shards
        ]

    def make_batcher(stage_seq: int, stage_batch: int, seed_offset: int):
        if variant.doc_difficulty_alpha is not None:
            windows, scores = difficulty_pool
            return DifficultyWindowBatcher(
                data.train_shards, windows, scores, stage_seq, stage_batch,
                variant.doc_difficulty_alpha, seed + seed_offset)
        return TokenBatcher(
            data.train_shards, stage_seq, stage_batch, mode="stream",
            seed=seed + seed_offset, shard_weights=shard_weights,
        )

    autocast_ctx = make_autocast_ctx(args)
    steps = variant.steps if variant.steps is not None else args.steps
    warmup = (variant.warmup_steps if variant.warmup_steps is not None
              else max(1, int(steps * variant.warmup_frac)))
    flops_step = estimate_flops_per_step(cfg, seq_len, batch)
    optimizer_flops = (
        newton_schulz_flops(model, iterations=variant.ns_steps)
        if variant.optimizer in ("normuon", "muon") else 0.0
    )
    grad_norms: list[float] = []
    losses: list[float] = []
    val_curve: list[dict] = []
    nonfinite = 0
    tokens = 0
    train_seconds = 0.0
    eval_seconds = 0.0
    torch.cuda.reset_peak_memory_stats()
    model.train()
    stage_boundaries = [int(steps * (i + 1) / len(stages)) for i in range(len(stages))]
    current_stage = 0
    stage_batchers = {
        index: make_batcher(stage_seq, max(1, batch * seq_len // stage_seq), index)
        for index, stage_seq in enumerate(stages)
    }
    if frozen_params:
        for p in frozen_params:
            p.requires_grad_(False)
    # FP16 + dinamik loss scaling (yalniz fp16 autocast ile ve istenirse).
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(args.autocast == "fp16"
                         and args.loss_scale == "dynamic"))
    started = time.perf_counter()
    for step in range(steps):
        while current_stage < len(stages) - 1 and step >= stage_boundaries[current_stage]:
            current_stage += 1
        batcher = stage_batchers[current_stage]
        lr = lr_at(step, steps, variant.lr, warmup, variant.schedule,
                   variant.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("_lr_scale", 1.0)
        if isinstance(optimizer, (ScheduleFreeAdamW, ScheduleFreePlus)):
            optimizer.train()
        if (frozen_params and variant.freeze_until_frac > 0
                and step == int(steps * variant.freeze_until_frac)):
            for p in frozen_params:
                p.requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_started = time.perf_counter()
        for _micro in range(variant.grad_accum):
            inputs, targets = batcher.next_batch()
            inputs = inputs.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            with autocast_ctx():
                loss = compute_loss(model, inputs, targets, variant, step, steps)
            scaled = loss / variant.grad_accum
            if scaler.is_enabled():
                scaler.scale(scaled).backward()
            else:
                scaled.backward()
            step_loss += float(loss.detach()) / variant.grad_accum
            tokens += inputs.numel()
        if variant.grad_centralize:
            centralize_gradients_(model.parameters())
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        max_norm = variant.grad_clip if variant.grad_clip is not None else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        if variant.agc_clip is not None:
            adaptive_gradient_clipping_(model.parameters(), clip=variant.agc_clip)
        grad_value = float(grad_norm)
        if not math.isfinite(grad_value) or not math.isfinite(step_loss):
            nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.update()
                continue  # fp16 tasmasi normaldir; kosu durdurulmaz
            break
        grad_norms.append(grad_value)
        losses.append(step_loss)
        if scaler.is_enabled():
            if isinstance(optimizer, ScheduleFreePlus):
                optimizer.step(function_value=step_loss)
            else:
                scaler.step(optimizer)
            scaler.update()
        elif isinstance(optimizer, ScheduleFreePlus):
            optimizer.step(function_value=step_loss)
        else:
            optimizer.step()
        train_seconds += time.perf_counter() - step_started
        if args.eval_every > 0 and (step + 1) % args.eval_every == 0:
            # Ara degerlendirme ortalama (x) agirliklariyla yapilir; aksi
            # halde gradyan noktasi (y) olculur ve egri yaniltici olur.
            schedule_free = isinstance(
                optimizer, (ScheduleFreeAdamW, ScheduleFreePlus))
            if schedule_free:
                optimizer.eval()
            eval_started = time.perf_counter()
            val_loss, val_bpb, _ = evaluate(
                model, data.val_shards["tr"] + data.val_shards["en"],
                args.seq, batch, 2, seed + 1, data.bytes_lut, autocast_ctx)
            eval_seconds += time.perf_counter() - eval_started
            if schedule_free:
                optimizer.train()
            val_curve.append({"step": step + 1, "tokens": tokens,
                              "val_loss": round(val_loss, 4),
                              "bpb": round(val_bpb, 4)})

    wall = time.perf_counter() - started
    if isinstance(optimizer, (ScheduleFreeAdamW, ScheduleFreePlus)):
        optimizer.eval()  # dogrulama/cikarim/checkpoint: ortalama x
    eval_started = time.perf_counter()
    all_val_shards = data.val_shards["tr"] + data.val_shards["en"]
    val_loss, val_bpb, val_tokens = evaluate(
        model, all_val_shards, args.seq, batch, args.val_batches,
        seed + 1000, data.bytes_lut, autocast_ctx)
    tr_loss, tr_bpb, _ = evaluate(
        model, data.val_shards["tr"], args.seq, batch, args.val_batches,
        seed + 2000, data.bytes_lut, autocast_ctx)
    en_loss, en_bpb, _ = evaluate(
        model, data.val_shards["en"], args.seq, batch, args.val_batches,
        seed + 3000, data.bytes_lut, autocast_ctx)
    # Farkli baglam uzunluklarinda ayri degerlendirme (P5 uzun baglam kalitesi).
    seq_evals = []
    for eval_seq in args.eval_seqs or []:
        if eval_seq == seq_len:
            continue
        extra_loss, extra_bpb, _ = evaluate(
            model, all_val_shards, eval_seq, batch, args.val_batches,
            seed + 4000 + eval_seq, data.bytes_lut, autocast_ctx)
        extra_tr_loss, extra_tr_bpb, _ = evaluate(
            model, data.val_shards["tr"], eval_seq, batch, args.val_batches,
            seed + 5000 + eval_seq, data.bytes_lut, autocast_ctx)
        extra_en_loss, extra_en_bpb, _ = evaluate(
            model, data.val_shards["en"], eval_seq, batch, args.val_batches,
            seed + 6000 + eval_seq, data.bytes_lut, autocast_ctx)
        seq_evals.append({
            "seq": eval_seq, "val_loss": round(extra_loss, 4),
            "bpb": round(extra_bpb, 4),
            "tr_bpb": round(extra_tr_bpb, 4),
            "en_bpb": round(extra_en_bpb, 4),
        })
    eval_seconds += time.perf_counter() - eval_started

    # Kararlilik ozetleri
    loss_med = float(np.median(losses)) if losses else float("nan")
    grad_med = float(np.median(grad_norms)) if grad_norms else float("nan")
    spikes = 0
    if len(losses) > 10:
        for i in range(10, len(losses)):
            window = np.median(losses[max(0, i - 25):i])
            if losses[i] > window + 0.5 and losses[i] > 1.2 * window:
                spikes += 1
    grad_spikes = sum(1 for g in grad_norms if g > 5.0 * grad_med) if grad_norms else 0
    final_train = float(np.mean(losses[-20:])) if losses else float("nan")
    # Aşamalı dizi uzunluğunda FLOP adım başına değişir: aşama ağırlıklı topla.
    boundaries = [0] + [int(steps * (i + 1) / len(stages)) for i in range(len(stages))]
    stage_flops = 0.0
    for index, stage_seq in enumerate(stages):
        count = boundaries[index + 1] - boundaries[index]
        stage_batch = max(1, batch * seq_len // stage_seq)
        stage_flops += count * estimate_flops_per_step(cfg, stage_seq, stage_batch)
    record = {
        "event": "run", "name": variant.name, "variant": variant.signature(),
        "seed": seed, "steps": steps, "tokens": tokens, "seq": seq_len,
        "batch": batch, "grad_accum": variant.grad_accum,
        "model_size": args.model_size, "params": cfg.parameter_count,
        "autocast": args.autocast, "loss_scale": args.loss_scale,
        "flops_per_step": flops_step,
        "optimizer_flops_per_step": round(optimizer_flops),
        "total_flops": stage_flops + optimizer_flops * steps,
        "train_loss": round(final_train, 4),
        "train_loss_median": round(loss_med, 4),
        "val_loss": round(val_loss, 4),
        "val_ppl": round(math.exp(min(val_loss, 50.0)), 3),
        "val_bpb": round(val_bpb, 4),
        "tr_loss": round(tr_loss, 4), "tr_bpb": round(tr_bpb, 4),
        "en_loss": round(en_loss, 4), "en_bpb": round(en_bpb, 4),
        "val_tokens": val_tokens,
        "tokens_per_second": round(tokens / max(train_seconds, 1e-9), 1),
        "train_seconds": round(train_seconds, 2),
        "eval_seconds": round(eval_seconds, 2),
        "wall_seconds": round(wall, 2),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "grad_norm_mean": round(float(np.mean(grad_norms)), 4) if grad_norms else None,
        "grad_norm_max": round(float(np.max(grad_norms)), 4) if grad_norms else None,
        "grad_norm_median": round(grad_med, 4),
        "loss_spikes": spikes, "grad_spikes": grad_spikes,
        "nonfinite": nonfinite,
        "loss_curve": losses[::max(1, len(losses) // 40)] if losses else [],
        "val_curve": val_curve,
        "seq_evals": seq_evals,
    }
    if args.save_model:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"{variant.name}-seed{seed}.pt"
        torch.save({"model": model.state_dict(), "config": asdict(cfg),
                    "variant": variant.signature(), "seed": seed}, path)
        record["checkpoint"] = str(path)
    del model, optimizer
    torch.cuda.empty_cache()
    return record


# --- Ana akis -------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ogrenme verimliligi pilotlari")
    parser.add_argument("--suite", default=None)
    parser.add_argument("--variants-json", type=Path, default=None)
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--model-size", default="50m")
    parser.add_argument("--arch", choices=("dense", "hybrid_fp"), default="dense")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seq", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--autocast", choices=("bf16", "fp16"),
                        default="bf16", help="T4 icin fp16 kullanin")
    parser.add_argument("--loss-scale", choices=("none", "dynamic"),
                        default="none", help="fp16 icin dinamik loss scaling")
    parser.add_argument("--native-sf", action="store_true",
                        help="native CUDA Schedule-Free adimini zorla")
    parser.add_argument("--no-native-sf", action="store_true",
                        help="native adimi kapat (varsayilan: varsa acik)")
    parser.add_argument("--eval-seqs", nargs="+", type=int, default=None,
                        help="egitimden sonra ek baglam uzunluklari")
    parser.add_argument("--domains", nargs="+", default=list(DEFAULT_DOMAINS))
    parser.add_argument("--shards-per-domain", type=int, default=2)
    parser.add_argument("--val-tokens", type=int, default=131072)
    parser.add_argument("--ref-model", type=Path, default=None,
                        help="zorluk skorlari icin referans checkpoint")
    parser.add_argument("--difficulty-windows", type=int, default=16384,
                        help="zorluk skorlanacak pencere havuzu boyutu")
    parser.add_argument("--noise-scale", action="store_true",
                        help="gradyan gurultu olcegi / kritik batch boyu olcumu")
    parser.add_argument("--noise-warmup", type=int, default=100,
                        help="gurultu olcumu oncesi isinma adimi")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR / "results.jsonl")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if not args.no_native_sf:
        # Basarili yapilandirmada varsayilan: uzanti varsa native adim acilir.
        sf_ops = None
        sf_dir = ROOT / "native" / "cuda" / "schedulefree"
        if sf_dir.exists():
            sys.path.insert(0, str(sf_dir))
            try:
                import sf_ops  # noqa: E402
            except Exception:  # noqa: BLE001 - uzanti yoksa saf PyTorch
                sf_ops = None
        if sf_ops is not None and sf_ops.available():
            set_native_step(sf_ops.native_step)
            print("native Schedule-Free adimi etkin", flush=True)
        elif args.native_sf:
            raise SystemExit(
                "native SF uzantisi yuklenemedi: "
                f"{None if sf_ops is None else sf_ops.load_error()}")
    if args.noise_scale:
        if not torch.cuda.is_available():
            raise SystemExit("GPU gerekli (CUDA bulunamadi)")
        data = load_pilot_data(args)
        record = run_noise_scale(data, args)
        print(json.dumps(record, indent=1), flush=True)
        args.results.parent.mkdir(parents=True, exist_ok=True)
        with open(args.results, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print("NOISE_SCALE_TAMAM", flush=True)
        return 0
    if args.variants_json is not None:
        raw = json.loads(args.variants_json.read_text(encoding="utf-8"))
        variants = [Variant(**row) for row in raw]
    elif args.suite is not None:
        variants = suite_variants(args.suite)
    else:
        raise SystemExit("--suite veya --variants-json gerekli")
    if args.only:
        wanted = set(args.only)
        variants = [v for v in variants if v.name in wanted]
        if not variants:
            raise SystemExit(f"--only hicbir varyantla eslesmedi: {sorted(wanted)}")
    if args.dry_run:
        for v in variants:
            print(v.name, v.signature())
        return 0
    if not torch.cuda.is_available():
        raise SystemExit("GPU gerekli (CUDA bulunamadi)")

    started = time.time()
    data = load_pilot_data(args)
    print(f"veri: {len(data.train_shards)} shard, {data.total_train_tokens/1e6:.1f}M train token, "
          f"TR val {sum(len(s) for s in data.val_shards['tr'])/1e6:.1f}M, "
          f"EN val {sum(len(s) for s in data.val_shards['en'])/1e6:.1f}M", flush=True)

    difficulty_pool = None
    if any(v.doc_difficulty_alpha is not None for v in variants):
        if args.ref_model is None or not args.ref_model.exists():
            raise SystemExit("pencere zorlugu icin --ref-model checkpoint gerekli")
        cache = RESULTS_DIR / f"difficulty_{args.seq}_{args.difficulty_windows}.npz"
        if cache.exists():
            cached = np.load(cache)
            windows = [(int(s), int(o)) for s, o in cached["windows"]]
            scores = cached["scores"]
            print(f"zorluk skorlari onbellekten: {cache}", flush=True)
        else:
            payload = torch.load(args.ref_model, map_location="cuda",
                                 weights_only=False)
            cfg = ModelConfig(**payload["config"])
            reference = CausalTransformer(cfg).cuda()
            reference.load_state_dict(payload["model"])
            autocast_ctx = make_autocast_ctx(args)
            windows = build_window_pool(data.train_shards, args.seq,
                                        args.difficulty_windows, args.seed)
            print(f"pencere zorluk skorlari hesaplaniyor ({len(windows)} pencere)...",
                  flush=True)
            scores = score_windows(reference, data.train_shards, windows, args.seq,
                                   autocast_ctx)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, windows=np.asarray(windows, dtype=np.int64),
                     scores=scores)
            del reference
            torch.cuda.empty_cache()
        difficulty_pool = (windows, scores)

    args.results.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for variant in variants:
        for seed_offset in range(args.seeds):
            seed = args.seed + 1000 * seed_offset
            tag = f"{variant.name}" + (f" [seed {seed}]" if args.seeds > 1 else "")
            print(f"== {tag} ==", flush=True)
            try:
                row = run_variant(variant, data, args, seed, difficulty_pool)
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                row = {"event": "run", "name": variant.name, "seed": seed,
                       "error": f"OOM: {exc}", "variant": variant.signature()}
            except Exception as exc:  # noqa: BLE001 - bir kosu seti durdurmaz
                torch.cuda.empty_cache()
                row = {"event": "run", "name": variant.name, "seed": seed,
                       "error": f"{type(exc).__name__}: {exc}",
                       "variant": variant.signature()}
            rows.append(row)
            with open(args.results, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            if "error" in row:
                print(f"   HATA: {row['error']}", flush=True)
            else:
                print(
                    f"   val {row['val_loss']:.4f} | bpb {row['val_bpb']:.4f} "
                    f"(TR {row['tr_bpb']:.4f} / EN {row['en_bpb']:.4f}) | "
                    f"{row['tokens_per_second']:.0f} tok/s | "
                    f"vram {row['peak_vram_gib']:.2f} GiB | "
                    f"gnorm {row['grad_norm_mean']} | spike {row['loss_spikes']}",
                    flush=True,
                )
    if args.json_out:
        args.json_out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"TOPLAM {time.time()-started:.1f}s | LEARN_EFF_PILOT_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
