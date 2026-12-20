"""GPU mimari matrisi harness'i: hibrit varyantlari tek komutla kosar.

Amac: GPU serbest kalinca 5-15M olcekli mimari pilotlari icin tekrar kullanilabilir
bir kosu duzenegi saglamak: varyant seti, esit-butce modlari, coklu seed, uzun
baglam sentetik gorevleri ve JSON + Markdown cikti.

Varyantlar (src/bozkurt/model/hybrid.py katman plani):
  dense_mha, dense_gqa, rwkv7, rglru, griffin (attention+rglru),
  gqa_rwkv7, gqa_rglru, gqa_moe, rwkv7_moe, gqa_rwkv7_moe

Kullanim:
  python scripts/gpu_arch_matrix.py --model-scale 5m --seq 512 --seeds 17 29 41 ^
      --equal token --steps 200 --device cuda
  python scripts/gpu_arch_matrix.py --smoke --device cpu --seq 128 --steps 3 ^
      --seeds 17 --variants dense_mha rwkv7 gqa_rwkv7_moe

Esit-butce modlari (her kosu satiri moduyla etiketlenir, tablolar moda gore ayrilir):
  - token:    butun varyantlar ayni token butcesini gorur (steps x seq x batch).
  - param:    d_model/ffn_dim ile dense_mha parametre hedefine yaklastirilir.
  - flop:     adim sayisi varyantin FLOP/adim tahminine gore olceklenir.
  - gpu_time: 1 isinma + 1 olcum adimiyla varyantin adim suresi kalibre edilir;
              adim sayisi dense_mha hedef suresine gore ayarlanir (duvar saati
              vekili; cihaz ne olursa olsun ayni ad).

Olcumler (kosu basina): val loss, TR/EN BPB (gercek UTF-8 bayt), tok/s, MFU
tahmini (--peak-tflops ya da bilinen GPU tablosu; CPU'da yok), tepe VRAM
(yalniz cuda), yinelemeli state / KV cache baytlari, egitim suresi, gradyan
normu (son ve ortalama, kirpma oncesi).

Uzun baglam sentetik gorevleri (V7 verisinden ayri degerlendirme seti):
  - associative_recall: rastgele anahtar-deger ciftleri, sonda tek sorgu.
  - multi_query_recall: ayni anahtara ardisik coklu sorgu.
  - needle: metin icine gomulu rastgele dizi; sonda dizi basi verilip devami istenir.

GPU KULLANIMI: --device cuda yolu kodlanmistir; bu ortamda kosulmadi. Duman testi
yalniz CPU'da, minik konfigle yapilir (--smoke).
"""

import argparse
import contextlib
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.config import ModelConfig  # noqa: E402
from bozkurt.dataset import (  # noqa: E402
    TokenBatcher,
    Vocab,
    fingerprint_of_vocab,
    load_shard,
)
from bozkurt.dataset.btid import TokenShard  # noqa: E402
from bozkurt.dataset.vocab import BOS_ID, EOS_ID, PAD_ID, UNK_ID  # noqa: E402
from bozkurt.model.hybrid import (  # noqa: E402
    HybridConfig,
    HybridDecoder,
    match_parameter_budget,
)
from bozkurt.model.moe import MoEFFN  # noqa: E402

VOCAB_PATH = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"
DEFAULT_DATA_DIR = ROOT / "data" / "tokenized_v7"
SEQ_OPTIONS = (512, 1024, 2048, 4096, 8192)
EQ_MODES = ("param", "token", "flop", "gpu_time")


# --- Olcek ve varyant tanimlari ---------------------------------------------------


@dataclass(frozen=True)
class ScalePreset:
    d_model: int
    n_layers: int


# d_model 64'un kati (head_dim 64), ffn = 2.75 * d_model; yaklasik parametre:
# 5.9M / 14.6M / 49.7M / 149.7M (tied gomme dahil, analitik).
SCALE_PRESETS: dict[str, ScalePreset] = {
    "5m": ScalePreset(192, 6),
    "15m": ScalePreset(256, 13),
    "50m": ScalePreset(384, 24),
    "150m": ScalePreset(512, 44),
}
SMOKE_PRESET = ScalePreset(64, 2)


@dataclass(frozen=True)
class VariantSpec:
    """Bir varyantin karisim tarifi (dense_mha disinda hepsi GQA'ya gore kurulur)."""

    recurrent_ratio: float
    recurrent_kind: str  # "rwkv7" | "rglru"
    layout: str
    gqa: bool
    moe: bool = False
    rglru_window: bool = False


VARIANTS: dict[str, VariantSpec] = {
    # Tek bilesen katkilari (once kosulacaklar)
    "dense_mha": VariantSpec(0.0, "rwkv7", "interleaved", gqa=False),
    "dense_gqa": VariantSpec(0.0, "rwkv7", "interleaved", gqa=True),
    "rwkv7": VariantSpec(1.0, "rwkv7", "interleaved", gqa=False),
    "rglru": VariantSpec(1.0, "rglru", "interleaved", gqa=False),
    "griffin": VariantSpec(0.5, "rglru", "interleaved", gqa=True, rglru_window=True),
    # Kombinasyonlar
    "gqa_rwkv7": VariantSpec(0.5, "rwkv7", "interleaved", gqa=True),
    "gqa_rglru": VariantSpec(0.5, "rglru", "interleaved", gqa=True),
    "gqa_moe": VariantSpec(0.0, "rwkv7", "interleaved", gqa=True, moe=True),
    "rwkv7_moe": VariantSpec(1.0, "rwkv7", "interleaved", gqa=False, moe=True),
    "gqa_rwkv7_moe": VariantSpec(0.5, "rwkv7", "interleaved", gqa=True, moe=True),
}

VARIANT_NOTES = {
    "dense_mha": "taban: tam dikkat, MHA",
    "dense_gqa": "tam dikkat, GQA (n_kv = n_heads/2)",
    "rwkv7": "tum katmanlar RWKV-7 tarzi WKV-7",
    "rglru": "tum katmanlar RG-LRU (Hawk gibi dikkatsiz)",
    "griffin": "%50 RG-LRU (pencereli) + %50 GQA, araya serpistirilmis",
    "gqa_rwkv7": "%50 RWKV-7 + %50 GQA",
    "gqa_rglru": "%50 RG-LRU + %50 GQA",
    "gqa_moe": "tam dikkat GQA + MoE FFN",
    "rwkv7_moe": "tam RWKV-7 + MoE FFN",
    "gqa_rwkv7_moe": "%50 RWKV-7 + %50 GQA + her katmanda MoE FFN",
}


def base_config(scale: str, seq_len: int, smoke: bool) -> ModelConfig:
    preset = SMOKE_PRESET if smoke else SCALE_PRESETS[scale]
    n_heads = max(1, preset.d_model // 64)
    return ModelConfig(
        d_model=preset.d_model,
        n_layers=preset.n_layers,
        n_heads=n_heads,
        ffn_dim=int(preset.d_model * 2.75),
        max_seq_len=seq_len,
    )


def variant_config(
    name: str, base: ModelConfig, args: argparse.Namespace
) -> HybridConfig:
    """Varyant tarifini HybridConfig'e cevirir (CLI override'lari uygulanir)."""
    spec = VARIANTS[name]
    n_kv = max(1, base.n_heads // 2) if spec.gqa else None
    ratio = spec.recurrent_ratio if args.recurrent_ratio is None else args.recurrent_ratio
    layout = spec.layout if args.layout is None else args.layout
    moe = spec.moe or args.moe
    rglru_window = args.rglru_window if (spec.rglru_window or args.rglru_window) else None
    return HybridConfig(
        base=replace(base, n_kv_heads=n_kv),
        recurrent_ratio=ratio,
        recurrent_kind=spec.recurrent_kind,
        layout=layout,
        moe=moe,
        moe_experts=args.moe_experts,
        moe_top_k=args.moe_top_k,
        rglru_window=rglru_window,
    )


# --- Veri ------------------------------------------------------------------------


def load_language_shards(
    data_dir: Path, langs: list[str], shards_per_lang: int, fingerprint: int
) -> dict[str, list[TokenShard]]:
    result: dict[str, list[TokenShard]] = {}
    for lang in langs:
        directory = data_dir / lang / "general"
        paths = sorted(directory.rglob("*.btok"))
        if len(paths) < shards_per_lang:
            raise ValueError(
                f"{directory} altinda {shards_per_lang} shard yok (bulunan {len(paths)})"
            )
        result[lang] = [
            load_shard(path, expected_fingerprint=fingerprint)
            for path in paths[:shards_per_lang]
        ]
    return result


def split_train_validation(
    shards: list[TokenShard], val_tokens: int, seq_len: int
) -> tuple[list[TokenShard], list[TokenShard]]:
    """Her shard'in son ``val_tokens`` tokeni dogrulamaya ayrilir."""
    train, validation = [], []
    need = seq_len + 1
    for shard in shards:
        take = min(val_tokens, max(0, len(shard) - need))
        if take < need:
            raise ValueError(f"shard dogrulama icin cok kisa: {shard.path}")
        train.append(
            TokenShard(
                shard.path,
                shard.tokens[: len(shard) - take],
                shard.vocab_size,
                shard.fingerprint,
            )
        )
        validation.append(
            TokenShard(
                shard.path,
                shard.tokens[len(shard) - take :],
                shard.vocab_size,
                shard.fingerprint,
            )
        )
    return train, validation


def byte_lookup(vocab: Vocab, vocab_size: int) -> np.ndarray:
    """Token basina metin bayti; ozel belirtecler BPB'den haric (UNK 1 bayt)."""
    table = np.zeros(vocab_size, dtype=np.int64)
    for token_id in range(vocab_size):
        table[token_id] = len(vocab.decode_bytes([token_id]))
    table[BOS_ID] = 0
    table[PAD_ID] = 0
    table[EOS_ID] = 0
    table[UNK_ID] = 1
    return table


# --- FLOP tahmini ---------------------------------------------------------------


def causal_pairs(seq_len: int, window: int | None) -> int:
    """Nedensel maskede izin verilen (q, k) cifti sayisi (arch_pilot ile ayni)."""
    if window is None or window >= seq_len:
        return seq_len * (seq_len + 1) // 2
    return window * (window + 1) // 2 + (seq_len - window) * window


def estimate_flops_per_step(
    config: HybridConfig, seq_len: int, batch: int
) -> float:
    """Bir egitim adiminin yaklasik FLOP'u.

    F = 6*N_aktif*T (agirlik matmulleri, ileri+geri)
      + dikkat skor matrisleri: 12*pairs*d_model (QK^T + AV, egitimde x3)
      + yinelemeli zaman karisimi: RWKV-7 ~ 3*(7*d*head_dim + 5*d)*T,
        RG-LRU ~ 3*7*d*T (recurrent_pilot ile ayni yaklasim).
    """
    base = config.base
    tokens = seq_len * batch
    flops = 6.0 * config.active_parameter_count * tokens
    attention_index = 0
    for spec in config.layer_plan:
        if spec.kind == "attention":
            pairs = causal_pairs(seq_len, base.layer_window_size(attention_index))
            flops += 12.0 * pairs * base.d_model
            attention_index += 1
        elif spec.kind == "rwkv7":
            per_token = 7.0 * base.d_model * base.head_dim + 5.0 * base.d_model
            flops += 3.0 * per_token * tokens
        else:  # rglru
            flops += 3.0 * 7.0 * base.d_model * tokens
            if config.rglru_window is not None:
                flops += (
                    12.0
                    * causal_pairs(seq_len, config.rglru_window)
                    * base.d_model
                )
    return flops


# --- Sentetik uzun baglam gorevleri ----------------------------------------------

SYNTH_TASKS = ("associative_recall", "multi_query_recall", "needle")

# Bayt tokenlari (< 256) kullanilir; araliklar ayrik ki anahtar/deger/dolgu
# karismasin ve ozel belirtecler (BOS/EOS/PAD/UNK) girmesin.
KEY_RANGE = (16, 48)
VALUE_RANGE = (64, 96)
FILLER_RANGE = (96, 160)
NEEDLE_RANGE = (160, 192)


def _pair_positions(rng: np.random.Generator, prefix: int, n_pairs: int) -> list[int]:
    """Prefix'i n_pairs dilime bolup her cifti kendi dilimine yerlestirir."""
    width = prefix // n_pairs
    if width < 2:
        raise ValueError("sentetik gorev icin seq cok kisa")
    return [
        slot * width + int(rng.integers(0, width - 1)) for slot in range(n_pairs)
    ]


def _synth_sample(
    task: str, seq_len: int, rng: np.random.Generator
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Tek ornek: (token dizisi, [(tam konum, hedef token)])."""
    if seq_len < 16:
        raise ValueError("seq en az 16 olmali (sentetik gorev)")
    tokens = rng.integers(*FILLER_RANGE, size=seq_len).astype(np.int64)
    n_pairs = max(2, min(8, seq_len // 16))

    if task == "associative_recall":
        prefix = seq_len - 2
        starts = _pair_positions(rng, prefix, n_pairs)
        keys = rng.choice(np.arange(*KEY_RANGE), size=n_pairs, replace=False)
        values = rng.choice(np.arange(*VALUE_RANGE), size=n_pairs, replace=False)
        for start, key, value in zip(starts, keys, values):
            tokens[start] = key
            tokens[start + 1] = value
        query = int(rng.integers(0, n_pairs))
        tokens[-2] = keys[query]
        tokens[-1] = values[query]
        return tokens, [(seq_len - 1, int(values[query]))]

    if task == "multi_query_recall":
        n_queries = max(2, min(6, seq_len // 32))
        prefix = seq_len - 2 * n_queries
        starts = _pair_positions(rng, prefix, n_pairs)
        keys = rng.choice(np.arange(*KEY_RANGE), size=n_pairs, replace=False)
        values = rng.choice(np.arange(*VALUE_RANGE), size=n_pairs, replace=False)
        for start, key, value in zip(starts, keys, values):
            tokens[start] = key
            tokens[start + 1] = value
        query = int(rng.integers(0, n_pairs))
        answers = []
        for index in range(n_queries):
            tokens[prefix + 2 * index] = keys[query]
            tokens[prefix + 2 * index + 1] = values[query]
            answers.append((prefix + 2 * index + 1, int(values[query])))
        return tokens, answers

    if task == "needle":
        needle_len = max(2, min(8, seq_len // 16))
        needle = rng.integers(*NEEDLE_RANGE, size=needle_len)
        start = int(rng.integers(0, seq_len - 2 * needle_len + 1))
        tokens[start : start + needle_len] = needle
        # Sonda: once needle[0] sorgu, ardindan needle[1:] hedefleri.
        tail_start = seq_len - needle_len
        tokens[tail_start] = needle[0]
        tokens[tail_start + 1 :] = needle[1:]
        answers = [
            (tail_start + offset, int(needle[offset]))
            for offset in range(1, needle_len)
        ]
        return tokens, answers

    raise ValueError(f"bilinmeyen sentetik gorev: {task!r}")


def synthetic_batch(
    task: str, seq_len: int, batch: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(tokens [B, seq], hedef-konum maskesi [B, seq-1])."""
    rng = np.random.default_rng(seed)
    rows, masks = [], []
    for _ in range(batch):
        tokens, answers = _synth_sample(task, seq_len, rng)
        mask = np.zeros(seq_len - 1, dtype=bool)
        for position, _target in answers:
            mask[position - 1] = True
        rows.append(tokens)
        masks.append(mask)
    return (
        torch.from_numpy(np.stack(rows)),
        torch.from_numpy(np.stack(masks)),
    )


@torch.no_grad()
def evaluate_synthetic(
    model: HybridDecoder,
    task: str,
    seq_len: int,
    batch: int,
    batches: int,
    seed: int,
    device: torch.device,
) -> dict:
    """Sentetik gorev: yalniz hedef konumlarda CE ve top-1 dogruluk."""
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    for index in range(batches):
        tokens, mask = synthetic_batch(task, seq_len, batch, seed + index)
        inputs = tokens[:, :-1].to(device)
        targets = tokens[:, 1:].to(device)
        mask = mask.to(device)
        logits = model(inputs)
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="none",
        ).view(targets.shape)
        total_loss += float(ce[mask].sum())
        correct += int((logits.argmax(dim=-1) == targets)[mask].sum())
        count += int(mask.sum())
    model.train()
    return {
        "loss": total_loss / max(count, 1),
        "acc": correct / max(count, 1),
        "positions": count,
    }


# --- Egitim / degerlendirme ------------------------------------------------------


def lr_at(step: int, steps: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast(args: argparse.Namespace, device: torch.device):
    if args.amp == "bf16" and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def moe_aux_loss(model: nn.Module) -> torch.Tensor | None:
    modules = [module for module in model.modules() if isinstance(module, MoEFFN)]
    if not modules:
        return None
    return torch.stack([module.last_aux_loss for module in modules]).sum()


def evaluate_v7(
    model: HybridDecoder,
    val_shards: dict[str, list[TokenShard]],
    seq_len: int,
    batch: int,
    val_batches: int,
    seed: int,
    bytes_lut: np.ndarray,
    device: torch.device,
) -> dict:
    """Dil basina val loss ve gercek UTF-8 baytindan BPB; toplam da doner."""
    model.eval()
    languages: dict[str, dict] = {}
    total_nats = 0.0
    total_tokens = 0
    with torch.no_grad():
        for lang, shards in val_shards.items():
            batcher = TokenBatcher(
                shards, seq_len, batch, mode="stream", seed=seed
            )
            lang_nats = 0.0
            lang_tokens = 0
            text_nats = 0.0
            text_bytes = 0
            for _ in range(val_batches):
                inputs, targets = batcher.next_batch()
                inputs = inputs.to(device)
                targets = targets.to(device)
                logits = model(inputs)
                ce = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    reduction="none",
                )
                lang_nats += float(ce.sum())
                lang_tokens += targets.numel()
                byte_counts = bytes_lut[targets.cpu().numpy()]
                text_mask = byte_counts > 0
                text_nats += float(ce.view(targets.shape)[text_mask].sum())
                text_bytes += int(byte_counts[text_mask].sum())
            languages[lang] = {
                "val_loss": lang_nats / max(lang_tokens, 1),
                "bpb": text_nats / max(text_bytes, 1) / math.log(2.0),
                "tokens": lang_tokens,
                "bytes": text_bytes,
            }
            total_nats += lang_nats
            total_tokens += lang_tokens
    model.train()
    row = {
        "val_loss": total_nats / max(total_tokens, 1),
        "languages": languages,
    }
    for lang in ("en", "tr"):
        entry = languages.get(lang)
        row[f"val_loss_{lang}"] = entry["val_loss"] if entry else None
        row[f"bpb_{lang}"] = entry["bpb"] if entry else None
    return row


def _gpu_peak_tflops(device: torch.device) -> float | None:
    """Kaba bf16 dense tepe TFLOPS tablosu (yalniz MFU tahmini icin)."""
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device).upper()
    table = (
        ("H100", 989.0),
        ("A100", 312.0),
        ("L40", 181.0),
        ("L4", 121.0),
        ("4090", 165.0),
        ("3090", 71.0),
        ("V100", 125.0),
        ("T4", 65.0),
    )
    for key, value in table:
        if key in name:
            return value
    return None


def run_one(
    name: str,
    config: HybridConfig,
    steps: int,
    args: argparse.Namespace,
    seed: int,
    train_shards: list[TokenShard],
    val_shards: dict[str, list[TokenShard]],
    bytes_lut: np.ndarray,
    equal_label: str,
    peak_tflops: float | None,
) -> dict:
    device = torch.device(args.device)
    torch.manual_seed(seed)
    model = HybridDecoder(config).to(device)
    actual_params = model.parameter_count()
    if actual_params != config.parameter_count:
        raise RuntimeError(
            f"parametre uyusmazligi ({name}): analitik {config.parameter_count}, "
            f"gercek {actual_params}"
        )
    fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=fused
    )
    batcher = TokenBatcher(
        train_shards, args.seq, args.batch, mode="stream", seed=seed
    )
    warmup = max(1, int(steps * args.warmup_frac))
    flops_step = estimate_flops_per_step(config, args.seq, args.batch)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    grad_norms: list[float] = []
    losses: list[float] = []
    model.train()
    _sync(device)
    started = time.perf_counter()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, args.lr, warmup)
        inputs, targets = batcher.next_batch()
        inputs = inputs.to(device)
        targets = targets.to(device)
        with _autocast(args, device):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
            )
            aux = moe_aux_loss(model)
            if aux is not None:
                loss = loss + args.aux_coef * aux
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        grad_norms.append(float(grad_norm))
        losses.append(float(loss.detach()))
    _sync(device)
    train_seconds = time.perf_counter() - started

    peak_vram_mb = None
    if device.type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    eval_seed = args.eval_seed
    val = evaluate_v7(
        model,
        val_shards,
        args.seq,
        args.batch,
        args.val_batches,
        eval_seed,
        bytes_lut,
        device,
    )
    synth: dict[str, dict] = {}
    if args.synth_batches > 0:
        for index, task in enumerate(SYNTH_TASKS):
            synth[task] = evaluate_synthetic(
                model,
                task,
                args.seq,
                args.synth_batch,
                args.synth_batches,
                args.synth_seed + 101 * index,
                device,
            )

    state = config.inference_state_bytes(args.seq)
    tokens = steps * args.seq * args.batch
    total_flops = flops_step * steps
    tok_per_s = tokens / max(train_seconds, 1e-9)
    mfu = (
        total_flops / max(train_seconds, 1e-9) / (peak_tflops * 1e12)
        if peak_tflops
        else None
    )
    return {
        "variant": name,
        "seed": seed,
        "equal_mode": args.equal,
        "equal_label": equal_label,
        "params_total": config.parameter_count,
        "params_active": config.active_parameter_count,
        "d_model": config.base.d_model,
        "ffn_dim": config.base.ffn_dim,
        "n_heads": config.base.n_heads,
        "n_kv_heads": config.base.effective_n_kv_heads,
        "recurrent_ratio": config.recurrent_ratio,
        "recurrent_kind": config.recurrent_kind,
        "layout": config.layout,
        "layer_plan": config.plan_label,
        "moe": config.moe,
        "steps": steps,
        "seq": args.seq,
        "batch": args.batch,
        "tokens": tokens,
        "flops_per_step": flops_step,
        "total_flops": total_flops,
        "train_loss": float(np.mean(losses[-5:])),
        "val_loss": val["val_loss"],
        "val_loss_en": val["val_loss_en"],
        "val_loss_tr": val["val_loss_tr"],
        "bpb_en": val["bpb_en"],
        "bpb_tr": val["bpb_tr"],
        "tok_per_s": tok_per_s,
        "mfu": mfu,
        "peak_vram_mb": peak_vram_mb,
        "duration_s": train_seconds,
        "grad_norm_last": grad_norms[-1] if grad_norms else None,
        "grad_norm_mean": float(np.mean(grad_norms)) if grad_norms else None,
        "recurrent_state_bytes": state["recurrent_state_bytes"],
        "kv_cache_bytes": state["kv_cache_bytes"],
        "inference_state_bytes": state["total_bytes"],
        "synth": synth,
    }


# --- Ozet ve Markdown ------------------------------------------------------------


def mean_std(values: list[float | None]) -> tuple[float | None, float | None]:
    clean = [value for value in values if value is not None]
    if not clean:
        return None, None
    mean = statistics.fmean(clean)
    std = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return mean, std


def summarize(runs: list[dict]) -> list[dict]:
    """(equal_mode, varyant) basina ortalama +/- standart sapma."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        grouped.setdefault((run["equal_mode"], run["variant"]), []).append(run)
    rows = []
    for (mode, variant), items in grouped.items():
        row: dict = {
            "equal_mode": mode,
            "variant": variant,
            "equal_label": items[0]["equal_label"],
            "seeds": len(items),
            "layer_plan": items[0]["layer_plan"],
            "params_total": items[0]["params_total"],
            "params_active": items[0]["params_active"],
            "steps": items[0]["steps"],
            "seq": items[0]["seq"],
            "recurrent_state_bytes": items[0]["recurrent_state_bytes"],
            "kv_cache_bytes": items[0]["kv_cache_bytes"],
        }
        for key in (
            "val_loss",
            "bpb_en",
            "bpb_tr",
            "tok_per_s",
            "mfu",
            "peak_vram_mb",
            "duration_s",
            "grad_norm_last",
        ):
            row[f"{key}_mean"], row[f"{key}_std"] = mean_std(
                [item.get(key) for item in items]
            )
        for task in SYNTH_TASKS:
            row[f"{task}_acc_mean"], row[f"{task}_acc_std"] = mean_std(
                [item["synth"].get(task, {}).get("acc") for item in items]
            )
        rows.append(row)
    return rows


def _fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _fmt_pm(mean: float | None, std: float | None, digits: int = 4) -> str:
    if mean is None:
        return "-"
    return f"{mean:.{digits}f} +- {std:.{digits}f}"


def _fmt_int(value: int | None) -> str:
    return "-" if value is None else f"{value:,}"


def render_markdown(
    args: argparse.Namespace,
    settings: dict,
    summaries: list[dict],
) -> str:
    lines: list[str] = [
        "# GPU Mimari Matrisi - Kosu Raporu",
        "",
        f"Cihaz: `{args.device}` | olcek: `{'smoke' if args.smoke else args.model_scale}` | "
        f"seq: {args.seq} | esitlik: `{args.equal}` | seed: {len(args.seeds)}",
        "",
        "## Ayarlar",
        "",
        "| alan | deger |",
        "|---|---|",
    ]
    for key in (
        "command",
        "device",
        "model_scale",
        "seq",
        "batch",
        "steps",
        "seeds",
        "equal",
        "d_model",
        "n_layers",
        "n_heads",
        "ffn_dim",
        "moe_experts",
        "moe_top_k",
        "lr",
        "weight_decay",
        "data_dir",
        "languages",
    ):
        lines.append(f"| {key} | {settings.get(key)} |")

    lines += [
        "",
        "## Varyant matrisi",
        "",
        "| varyant | plan | tarif |",
        "|---|---|---|",
    ]
    for name in args.variants:
        plan = next(
            (row["layer_plan"] for row in summaries if row["variant"] == name), "-"
        )
        lines.append(f"| {name} | `{plan}` | {VARIANT_NOTES[name]} |")

    lines += [
        "",
        "## Sonuclar (seed ortalamasi +/- std)",
        "",
        "BPB gercek UTF-8 baytindan; synth: hedef konumlarda top-1 dogruluk.",
        "",
        "| varyant | plan | params (aktif) | adim | val loss | BPB EN | BPB TR | "
        "tok/s | MFU | VRAM MB | yineleme B | KV B | recall | multi-q | needle |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {variant} | `{plan}` | {params} ({active}) | {steps} | {loss} | "
            "{bpb_en} | {bpb_tr} | {tps} | {mfu} | {vram} | {rec} | {kv} | "
            "{recall} | {multi} | {needle} |".format(
                variant=row["variant"],
                plan=row["layer_plan"],
                params=_fmt_int(row["params_total"]),
                active=_fmt_int(row["params_active"]),
                steps=row["steps"],
                loss=_fmt_pm(row["val_loss_mean"], row["val_loss_std"]),
                bpb_en=_fmt_pm(row["bpb_en_mean"], row["bpb_en_std"]),
                bpb_tr=_fmt_pm(row["bpb_tr_mean"], row["bpb_tr_std"]),
                tps=_fmt(row["tok_per_s_mean"], 1),
                mfu=_fmt(row["mfu_mean"], 3),
                vram=_fmt(row["peak_vram_mb_mean"], 0),
                rec=_fmt_int(row["recurrent_state_bytes"]),
                kv=_fmt_int(row["kv_cache_bytes"]),
                recall=_fmt(row["associative_recall_acc_mean"], 3),
                multi=_fmt(row["multi_query_recall_acc_mean"], 3),
                needle=_fmt(row["needle_acc_mean"], 3),
            )
        )

    lines += [
        "",
        "## Notlar",
        "",
        "- Parametre sayisi analitik `HybridConfig.parameter_count`; her kosuda "
        "gercek model sayimiyla assert edilir.",
        "- Aktif parametre MoE'de token basina calisan kismidir (router + top-k uzman).",
        "- MFU tahmini kaba bir bf16 tepe TFLOPS tablosuna dayanir; CPU'da yoktur.",
        "- Tepe VRAM yalniz cuda'da olculur (`max_memory_allocated`).",
        "- Yineleme state / KV cache baytlari batch=1, fp32, verilen seq icin "
        "`inference_state_bytes` ile analitik hesaplanir.",
        "- Sentetik gorevler V7 verisinden bagimsiz degerlendirme setleridir; "
        "egitim verisine karismaz.",
        "- RWKV-7 tarzi blok saf PyTorch'tur (zaman uzerinde acik dongu) ve "
        "GPU'da resmi cekirdeklere gore yavastir; sureler mimari karsilastirmasi "
        "icin temkinli okunmalidir.",
        "",
    ]
    return "\n".join(lines)


# --- Ana akis -------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GPU mimari matrisi harness'i (hibrit varyantlar, esit butce)"
    )
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=None,
                        help="varsayilan: tum varyantlar")
    parser.add_argument("--model-scale", choices=list(SCALE_PRESETS), default="5m")
    parser.add_argument("--seq", type=int, default=512,
                        help="bağlam uzunluğu; önerilen 512/1024/2048/4096/8192")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41],
                        help="en az 3 (duman testi haric)")
    parser.add_argument("--equal", choices=list(EQ_MODES), default="token")
    parser.add_argument("--steps", type=int, default=200,
                        help="token modunda varyant basina adim")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--smoke", action="store_true",
                        help="minik CPU konfigurasyonu (d_model 64, 2 katman); "
                             "olcek yerine bu kullanilir, seed sayisi serbest")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--langs", nargs="+", default=["en", "tr"])
    parser.add_argument("--shards", type=int, default=2,
                        help="dil basina egitim shard sayisi")
    parser.add_argument("--val-tokens", type=int, default=0,
                        help="her shard'in sonundan val'e ayrilan token; "
                             "0 = max(4096, 2*seq)")
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--aux-coef", type=float, default=0.01,
                        help="MoE yuk dengeleme kaybi katsayisi")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--amp", choices=["none", "bf16"], default="none",
                        help="yalniz cuda'da bf16 autocast")
    parser.add_argument("--peak-tflops", type=float, default=None,
                        help="MFU icin tepe TFLOPS (yoksa bilinen GPU tablosu)")
    parser.add_argument("--moe-experts", type=int, default=4)
    parser.add_argument("--moe-top-k", type=int, default=2)
    parser.add_argument("--rglru-window", type=int, default=512,
                        help="RG-LRU pencere dikkati (griffin) boyu; 0 kapatir")
    parser.add_argument("--recurrent-ratio", type=float, default=None,
                        choices=[0.25, 0.5, 0.75],
                        help="tum varyantlarda yinelemeli orani gecersiz kil")
    parser.add_argument("--layout", default=None,
                        choices=["interleaved", "recurrent_first", "attention_first"])
    parser.add_argument("--moe", action="store_true",
                        help="tum varyantlarda MoE FFN'i zorla")
    parser.add_argument("--eval-seed", type=int, default=1234)
    parser.add_argument("--synth-seed", type=int, default=999)
    parser.add_argument("--synth-batches", type=int, default=4,
                        help="sentetik gorev basina batch; 0 kapatir")
    parser.add_argument("--synth-batch", type=int, default=4)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.seq < 16:
        raise SystemExit("--seq en az 16 olmali")
    if args.batch < 1 or args.steps < 1:
        raise SystemExit("--batch ve --steps pozitif olmali")
    if len(args.seeds) < 3 and not args.smoke:
        raise SystemExit("--seeds en az 3 deger gerektirir (duman testi haric)")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda istendi ama CUDA kullanilabilir degil")
    args.rglru_window = args.rglru_window if args.rglru_window > 0 else None
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.variants is None:
        args.variants = list(VARIANTS)
    torch.set_num_threads(max(1, args.threads))
    device = torch.device(args.device)

    base = base_config(args.model_scale, args.seq, args.smoke)
    val_tokens = args.val_tokens if args.val_tokens > 0 else max(4096, 2 * args.seq)

    vocab = Vocab.load(VOCAB_PATH)
    bytes_lut = byte_lookup(vocab, base.vocab_size)
    fingerprint = fingerprint_of_vocab(VOCAB_PATH)
    shards_by_lang = load_language_shards(
        args.data_dir, args.langs, args.shards, fingerprint
    )
    train_shards: list[TokenShard] = []
    val_shards: dict[str, list[TokenShard]] = {}
    for lang, shards in shards_by_lang.items():
        train, validation = split_train_validation(shards, val_tokens, args.seq)
        train_shards.extend(train)
        val_shards[lang] = validation

    configs: dict[str, HybridConfig] = {}
    for name in args.variants:
        try:
            configs[name] = variant_config(name, base, args)
        except ValueError as error:
            raise SystemExit(f"{name}: {error}") from error

    # Esit parametre: referans her zaman dense_mha'dir (secilmemis olsa da kurulur).
    reference = variant_config("dense_mha", base, args)
    target_params = reference.parameter_count
    target_flops = estimate_flops_per_step(reference, args.seq, args.batch) * args.steps
    peak_tflops = args.peak_tflops or _gpu_peak_tflops(device)

    equal_labels: dict[str, str] = {}
    steps_by_variant: dict[str, int] = {}
    if args.equal == "param":
        configs = {
            name: match_parameter_budget(config, target_params)
            for name, config in configs.items()
        }
    if args.equal == "flop":
        for name, config in configs.items():
            flops = estimate_flops_per_step(config, args.seq, args.batch)
            steps_by_variant[name] = max(1, round(target_flops / flops))
    if args.equal == "gpu_time":
        # Duvar saati vekili: 1 isinma + 1 olcum adimiyla adim suresi kalibre edilir.
        dense_seconds = calibrate_step_seconds(reference, args, train_shards, device)
        for name, config in configs.items():
            seconds = calibrate_step_seconds(config, args, train_shards, device)
            steps_by_variant[name] = max(1, round(dense_seconds * args.steps / seconds))
    for name, config in configs.items():
        steps = steps_by_variant.get(name, args.steps)
        if args.equal == "param":
            equal_labels[name] = f"param@{config.parameter_count:,}"
        elif args.equal == "flop":
            equal_labels[name] = (
                f"flop@{estimate_flops_per_step(config, args.seq, args.batch) * steps:.3e}"
            )
        elif args.equal == "gpu_time":
            equal_labels[name] = f"gpu_time@{steps} adim"
        else:
            equal_labels[name] = f"token@{steps * args.seq * args.batch:,}"

    print(
        f"cihaz={args.device} olcek={'smoke' if args.smoke else args.model_scale} "
        f"seq={args.seq} batch={args.batch} esitlik={args.equal} "
        f"varyant={len(configs)} seed={len(args.seeds)}",
        flush=True,
    )
    for name, config in configs.items():
        state = config.inference_state_bytes(args.seq)
        print(
            f"  {name}: plan='{config.plan_label}' params={config.parameter_count:,} "
            f"(aktif {config.active_parameter_count:,}) adim={steps_by_variant.get(name, args.steps)} "
            f"state={state['total_bytes']:,}B",
            flush=True,
        )

    runs: list[dict] = []
    for name, config in configs.items():
        for seed in args.seeds:
            run = run_one(
                name,
                config,
                steps_by_variant.get(name, args.steps),
                args,
                seed,
                train_shards,
                val_shards,
                bytes_lut,
                equal_labels[name],
                peak_tflops,
            )
            runs.append(run)
            synth = run["synth"]
            print(
                f"  {name} seed={seed}: val {run['val_loss']:.4f} "
                f"BPB en/tr {_fmt(run['bpb_en'])}/{_fmt(run['bpb_tr'])} "
                f"tok/s {run['tok_per_s']:.0f} recall {_fmt(synth.get('associative_recall', {}).get('acc'), 3)} "
                f"({run['duration_s']:.1f}s)",
                flush=True,
            )

    summaries = summarize(runs)
    settings = {
        "command": " ".join(sys.argv),
        "device": args.device,
        "model_scale": "smoke" if args.smoke else args.model_scale,
        "seq": args.seq,
        "batch": args.batch,
        "steps": args.steps,
        "seeds": args.seeds,
        "equal": args.equal,
        "d_model": base.d_model,
        "n_layers": base.n_layers,
        "n_heads": base.n_heads,
        "ffn_dim": base.ffn_dim,
        "moe_experts": args.moe_experts,
        "moe_top_k": args.moe_top_k,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "data_dir": str(args.data_dir),
        "languages": args.langs,
    }
    markdown = render_markdown(args, settings, summaries)
    print("\n" + markdown, flush=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "settings": settings,
                    "variants": {
                        name: {
                            "spec": VARIANTS[name].__dict__,
                            "note": VARIANT_NOTES[name],
                        }
                        for name in args.variants
                    },
                    "runs": runs,
                    "summary": summaries,
                },
                indent=1,
                default=str,
            ),
            encoding="utf-8",
        )
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(markdown, encoding="utf-8")
    print("GPU_ARCH_MATRIX_TAMAM", flush=True)
    return 0


def calibrate_step_seconds(
    config: HybridConfig,
    args: argparse.Namespace,
    train_shards: list[TokenShard],
    device: torch.device,
) -> float:
    """1 isinma + 1 olcum adimi; gpu_time esitligi icin adim suresi tahmini."""
    torch.manual_seed(0)
    model = HybridDecoder(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    batcher = TokenBatcher(
        train_shards, args.seq, min(args.batch, 1), mode="stream", seed=0
    )
    model.train()

    def step() -> None:
        inputs, targets = batcher.next_batch()
        inputs = inputs.to(device)
        targets = targets.to(device)
        with _autocast(args, device):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    step()  # isinma
    _sync(device)
    started = time.perf_counter()
    step()
    _sync(device)
    return time.perf_counter() - started


if __name__ == "__main__":
    raise SystemExit(main())
