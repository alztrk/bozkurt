"""MobileLLM referansli parametre dagilimi: 150M aday tablosu + 5-15M CPU eleme.

MobileLLM (Liu et al., ICML 2024; https://arxiv.org/abs/2402.14905 ,
https://github.com/facebookresearch/MobileLLM) sub-billion olcekte
- SwiGLU,
- derin/ince (deep and thin) mimari,
- paylasimli gomme (tied embedding),
- grouped-query attention (GQA)
ilkelerini one cikarir. Burada ayni ailede (dense GQA + SwiGLU + tied gomme)
dort aday aile karsilastirilir: genis/sig, dengeli, dar/derin, cok dar/cok derin.

Iki mod:
- ``--mode table`` (varsayilan): 150M hedefi icin hidden adaylari
  {384, 512, 640, 768, 1024}, head_dim 64, GQA 4:1, FFN 128'in kati.
  Her hidden icin FFN orani {2, 2.75, 4} denenir; katman sayisi butceye en
  yakin olacak sekilde secilir. Parametre ``ModelConfig.parameter_count`` ile
  dogrulanir (``--verify`` gercek modeli meta cihazda da kurar).
- ``--mode pilot``: 5-15M olcekli dort aile adayi, ``arch_pilot.py`` ile ayni
  veri/BPB kaliplari, 400 adim, tek seed CPU eleme. 150M egitimi GPU'da
  yapilacak; burada yalniz tablo ve kucuk olcek eleme var.

Kullanim:
  python scripts/param_mobilellm.py
  python scripts/param_mobilellm.py --mode both --steps 400 --threads 3
  python scripts/param_mobilellm.py --mode pilot --json-out C:\\tmp\\mobilellm.json

GPU kullanilmaz: cihaz her zaman CPU'dur; torch.cuda'ya dokunulmaz.
"""

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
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
from bozkurt.model.transformer import CausalTransformer  # noqa: E402

VOCAB_PATH = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"
DEFAULT_DATA_DIR = ROOT / "data" / "tokenized_v7" / "en" / "general"
TARGET_150M = 150_000_000
HIDDEN_CANDIDATES = (384, 512, 640, 768, 1024)
FFN_RATIOS = (2.0, 2.75, 4.0)
FFN_STEP = 128
HEAD_DIM = 64
GQA_RATIO = 4  # n_heads / n_kv_heads


# --- Konfigurasyon --------------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    name: str
    family: str
    cfg: ModelConfig
    ffn_ratio_target: float
    note: str = ""


def _cfg(
    d_model: int,
    n_layers: int,
    head_dim: int,
    ffn_dim: int,
    n_kv_heads: int | None = None,
    seq_len: int = 128,
) -> ModelConfig:
    return ModelConfig(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=d_model // head_dim,
        ffn_dim=ffn_dim,
        n_kv_heads=n_kv_heads,
        max_seq_len=seq_len,
    )


def _round_to(value: float, step: int) -> int:
    """Yarim yukari yuvarlama (Python round'un banker's rounding'i yerine)."""
    return int(math.floor(value / step + 0.5)) * step


def gqa_heads(d_model: int, head_dim: int = HEAD_DIM, ratio: int = GQA_RATIO) -> tuple[int, int]:
    """(n_heads, n_kv_heads); GQA orani verilir, en az 1 KV basi."""
    n_heads = d_model // head_dim
    if n_heads < 1:
        raise ValueError(f"d_model {d_model} head_dim {head_dim} icin cok kucuk")
    return n_heads, max(1, n_heads // ratio)


def tune_layers(
    d_model: int,
    ffn_dim: int,
    target: int,
    head_dim: int = HEAD_DIM,
    gqa_ratio: int = GQA_RATIO,
    max_layers: int = 256,
) -> int:
    """Hedef parametre butcesine en yakin katman sayisi."""
    _n_heads, n_kv = gqa_heads(d_model, head_dim, gqa_ratio)
    best_layers, best_err = 1, None
    for n_layers in range(1, max_layers + 1):
        cfg = _cfg(d_model, n_layers, head_dim, ffn_dim, n_kv_heads=n_kv)
        err = abs(cfg.parameter_count - target)
        if best_err is None or err < best_err:
            best_layers, best_err = n_layers, err
    return best_layers


def family_of(d_model: int, n_layers: int) -> str:
    """Derinlik/genislik oranina gore aday aile (sinirlar pilot icin de gecerli)."""
    depth_ratio = n_layers / d_model
    if depth_ratio <= 0.02:
        return "genis/sig"
    if depth_ratio <= 0.04:
        return "dengeli"
    if depth_ratio <= 0.12:
        return "dar/derin"
    return "cok dar/cok derin"


def signature(cfg: ModelConfig) -> tuple[int, ...]:
    return (
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.ffn_dim,
        cfg.effective_n_kv_heads,
    )


def dedupe(specs: list[Spec]) -> list[Spec]:
    seen: set[tuple[int, ...]] = set()
    unique: list[Spec] = []
    for spec in specs:
        sig = signature(spec.cfg)
        if sig in seen:
            continue
        seen.add(sig)
        unique.append(spec)
    return unique


# --- 150M adaylari --------------------------------------------------------------

def build_150m_candidates(target: int = TARGET_150M) -> list[Spec]:
    """hidden adaylari x FFN orani; katman sayisi butceye gore ayarlanir."""
    specs: list[Spec] = []
    for d_model in HIDDEN_CANDIDATES:
        n_heads, n_kv = gqa_heads(d_model)
        for ratio in FFN_RATIOS:
            ffn_dim = max(FFN_STEP, _round_to(d_model * ratio, FFN_STEP))
            n_layers = tune_layers(d_model, ffn_dim, target)
            cfg = _cfg(d_model, n_layers, HEAD_DIM, ffn_dim, n_kv_heads=n_kv,
                      seq_len=2048)
            specs.append(
                Spec(
                    name=f"d{d_model}_L{n_layers}_f{ffn_dim}",
                    family=family_of(d_model, n_layers),
                    cfg=cfg,
                    ffn_ratio_target=ratio,
                    note=f"hedef FFN orani {ratio:g}",
                )
            )
    return dedupe(specs)


# --- FLOP tahmini ---------------------------------------------------------------

def causal_pairs(seq_len: int) -> int:
    return seq_len * (seq_len + 1) // 2


def estimate_flops_per_step(cfg: ModelConfig, seq_len: int, batch: int) -> float:
    """6*N*T (agirlik matmulleri) + 12*d_model*pairs*L (QK^T + AV skorlari)."""
    tokens = seq_len * batch
    attention = 12.0 * cfg.d_model * causal_pairs(seq_len) * cfg.n_layers
    return 6.0 * cfg.parameter_count * tokens + attention


def embedding_share(cfg: ModelConfig) -> float:
    return cfg.vocab_size * cfg.d_model / cfg.parameter_count


# --- Veri -----------------------------------------------------------------------

def pick_shard_paths(data_dir: Path, count: int) -> list[Path]:
    paths = sorted(data_dir.rglob("*.btok"))
    if len(paths) < count:
        raise ValueError(f"{data_dir} altinda {count} shard yok (bulunan {len(paths)})")
    return paths[:count]


def split_train_validation(
    shards: list[TokenShard], val_tokens: int, seq_len: int
) -> tuple[list[TokenShard], list[TokenShard]]:
    """Her shard'in son val_tokens tokeni dogrulamaya ayrilir."""
    train, validation = [], []
    need = seq_len + 1
    for shard in shards:
        take = min(val_tokens, max(0, len(shard) - need))
        if take < need:
            raise ValueError(f"shard dogrulama icin cok kisa: {shard.path}")
        train.append(
            TokenShard(shard.path, shard.tokens[: len(shard) - take],
                       shard.vocab_size, shard.fingerprint)
        )
        validation.append(
            TokenShard(shard.path, shard.tokens[len(shard) - take:],
                       shard.vocab_size, shard.fingerprint)
        )
    return train, validation


def byte_lookup(vocab: Vocab, vocab_size: int) -> np.ndarray:
    """Token basina metin bayti; ozel belirtecler 0 (BPB'den haric)."""
    table = np.zeros(vocab_size, dtype=np.int64)
    for token_id in range(vocab_size):
        table[token_id] = len(vocab.decode_bytes([token_id]))
    table[BOS_ID] = 0
    table[PAD_ID] = 0
    table[EOS_ID] = 0
    table[UNK_ID] = 1
    return table


# --- Egitim / degerlendirme -----------------------------------------------------

def lr_at(step: int, steps: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def evaluate(
    model: CausalTransformer,
    val_shards: list[TokenShard],
    seq_len: int,
    batch: int,
    val_batches: int,
    seed: int,
    bytes_lut: np.ndarray,
) -> tuple[float, float]:
    """(val loss nat/token, BPB). Sabit seed her adayda ayni pencereleri verir."""
    model.eval()
    batcher = TokenBatcher(val_shards, seq_len, batch, mode="stream", seed=seed)
    total_nats = 0.0
    total_tokens = 0
    text_nats = 0.0
    text_bytes = 0
    with torch.no_grad():
        for _ in range(val_batches):
            inputs, targets = batcher.next_batch()
            logits = model(inputs)
            ce = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="none",
            )
            total_nats += float(ce.sum())
            total_tokens += targets.numel()
            byte_counts = bytes_lut[targets.numpy()]
            text_mask = byte_counts > 0
            text_nats += float(ce.view(targets.shape)[text_mask].sum())
            text_bytes += int(byte_counts[text_mask].sum())
    model.train()
    val_loss = total_nats / max(total_tokens, 1)
    bpb = text_nats / max(text_bytes, 1) / math.log(2.0)
    return val_loss, bpb


def run_variant(
    spec: Spec,
    seed: int,
    args: argparse.Namespace,
    train_shards: list[TokenShard],
    val_shards: list[TokenShard],
    bytes_lut: np.ndarray,
) -> dict:
    cfg = spec.cfg
    torch.manual_seed(seed)
    model = CausalTransformer(cfg)
    actual_params = model.parameter_count()
    if actual_params != cfg.parameter_count:
        raise RuntimeError(
            f"parametre uyusmazligi ({spec.name}): analitik {cfg.parameter_count}, "
            f"gercek {actual_params}"
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    batcher = TokenBatcher(train_shards, args.seq, args.batch, mode="stream", seed=seed)
    warmup = max(1, int(args.steps * args.warmup_frac))
    flops_step = estimate_flops_per_step(cfg, args.seq, args.batch)
    started = time.perf_counter()
    losses: list[float] = []
    model.train()
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args.steps, args.lr, warmup)
        inputs, targets = batcher.next_batch()
        logits = model(inputs)
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    seconds = time.perf_counter() - started
    val_loss, bpb = evaluate(
        model, val_shards, args.seq, args.batch, args.val_batches,
        args.eval_seed, bytes_lut,
    )
    return {
        "variant": spec.name,
        "family": spec.family,
        "seed": seed,
        "params": actual_params,
        "embedding_share": embedding_share(cfg),
        "flops_per_step": flops_step,
        "steps": args.steps,
        "tokens": args.steps * args.seq * args.batch,
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "head_dim": cfg.head_dim,
        "n_kv_heads": cfg.effective_n_kv_heads,
        "ffn_dim": cfg.ffn_dim,
        "ffn_ratio": cfg.ffn_dim / cfg.d_model,
        "train_loss": round(float(np.mean(losses[-5:])), 4),
        "val_loss": val_loss,
        "bpb": bpb,
        "seconds": seconds,
    }


# --- Raporlama ------------------------------------------------------------------

def print_150m_table(specs: list[Spec], target: int) -> None:
    print(
        f"150M adaylari (hedef {target:,}; head_dim {HEAD_DIM}, GQA {GQA_RATIO}:1, "
        f"FFN {FFN_STEP}'in kati, dense GQA + SwiGLU + tied gomme)"
    )
    print("| aile | d | L | bas | kv | ffn | oran | params | sapma | gomme % | FLOP/adim* |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for spec in sorted(specs, key=lambda s: (s.cfg.d_model, s.cfg.n_layers)):
        cfg = spec.cfg
        deviation = (cfg.parameter_count - target) / target
        flops = estimate_flops_per_step(cfg, seq_len=2048, batch=1)
        print(
            f"| {spec.family} | {cfg.d_model} | {cfg.n_layers} | {cfg.n_heads} | "
            f"{cfg.effective_n_kv_heads} | {cfg.ffn_dim} | {cfg.ffn_dim / cfg.d_model:.2f} | "
            f"{cfg.parameter_count:,} | {100 * deviation:+.1f}% | "
            f"{100 * embedding_share(cfg):.1f} | {flops:.3e} |"
        )
    print("* seq 2048, batch 1; 6*N*T + 12*d_model*pairs*L")


def verify_parameter_counts(specs: list[Spec]) -> None:
    """Gercek modeli meta cihazda kurup analitik sayimla karsilastirir."""
    print("\nMeta cihaz dogrulamasi (ModelConfig.parameter_count == model.parameter_count):")
    with torch.device("meta"):
        for spec in specs:
            model = CausalTransformer(spec.cfg)
            actual = model.parameter_count()
            if actual != spec.cfg.parameter_count:
                raise RuntimeError(
                    f"{spec.name}: analitik {spec.cfg.parameter_count}, gercek {actual}"
                )
            print(f"- {spec.name}: {actual:,} OK")
            del model


# --- Pilot adaylari -------------------------------------------------------------

PILOT_SPECS = (
    # (aile, d_model, FFN orani), hedef ~8M
    ("genis/sig", 256, 4.0),
    ("dengeli", 192, 2.75),
    ("dar/derin", 128, 3.0),
    ("cok dar/cok derin", 128, 2.0),
)


def build_pilot_candidates(target: int) -> list[Spec]:
    """5-15M olcekli dort aile adayi (ayni hedef butce)."""
    specs: list[Spec] = []
    for family, d_model, ratio in PILOT_SPECS:
        ffn_dim = max(FFN_STEP, _round_to(d_model * ratio, FFN_STEP))
        n_layers = tune_layers(d_model, ffn_dim, target)
        n_heads, n_kv = gqa_heads(d_model)
        cfg = _cfg(d_model, n_layers, HEAD_DIM, ffn_dim, n_kv_heads=n_kv, seq_len=128)
        specs.append(
            Spec(
                name=f"{family.replace('/', '_')}_d{d_model}_L{n_layers}_f{ffn_dim}",
                family=family,
                cfg=cfg,
                ffn_ratio_target=ratio,
            )
        )
    return dedupe(specs)


def print_pilot_table(rows: list[dict]) -> None:
    print(
        f"\n5-15M CPU eleme (tek seed, {rows[0]['steps']} adim; "
        "tam siralama icin 3 seed gerekir)"
    )
    print("| aile | d | L | bas | kv | ffn | params | FLOP/adim | val loss | BPB | sure (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in sorted(rows, key=lambda r: r["bpb"]):
        print(
            f"| {row['family']} | {row['d_model']} | {row['n_layers']} | {row['n_heads']} | "
            f"{row['n_kv_heads']} | {row['ffn_dim']} | {row['params']:,} | "
            f"{row['flops_per_step']:.3e} | {row['val_loss']:.4f} | {row['bpb']:.4f} | "
            f"{row['seconds']:.1f} |"
        )
    best = min(rows, key=lambda r: r["bpb"])
    print(f"\nTek seed en iyi BPB: {best['family']} ({best['variant']}, {best['bpb']:.4f})")


# --- Ana akis -------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MobileLLM referansli parametre dagilimi (150M tablo + 5-15M CPU eleme)"
    )
    parser.add_argument("--mode", choices=["table", "pilot", "both"], default="table")
    parser.add_argument("--target", type=int, default=TARGET_150M,
                        help="150M tablosu icin parametre hedefi")
    parser.add_argument("--pilot-target", type=int, default=8_000_000,
                        help="pilot adaylari icin parametre hedefi (5-15M)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--val-tokens", type=int, default=4096,
                        help="her shard'in sonundan dogrulamaya ayrilan token")
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=400, help="pilot adim (400-800)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--eval-seed", type=int, default=10_128,
                        help="dogrulama pencereleri; kosu seed'inden bagimsiz")
    parser.add_argument("--threads", type=int, default=3,
                        help="torch thread (paylasilan CPU; varsayilan 3)")
    parser.add_argument("--verify", action="store_true",
                        help="150M adaylarini meta cihazda gercek modelle dogrula")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    payload: dict = {"settings": vars(args) | {"data_dir": str(args.data_dir)}}

    if args.mode in ("table", "both"):
        specs = build_150m_candidates(args.target)
        print_150m_table(specs, args.target)
        if args.verify:
            verify_parameter_counts(specs)
        payload["table_150m"] = [
            {
                "name": spec.name,
                "family": spec.family,
                "d_model": spec.cfg.d_model,
                "n_layers": spec.cfg.n_layers,
                "n_heads": spec.cfg.n_heads,
                "n_kv_heads": spec.cfg.effective_n_kv_heads,
                "ffn_dim": spec.cfg.ffn_dim,
                "ffn_ratio": spec.cfg.ffn_dim / spec.cfg.d_model,
                "params": spec.cfg.parameter_count,
                "embedding_share": embedding_share(spec.cfg),
                "flops_per_step_seq2048": estimate_flops_per_step(
                    spec.cfg, seq_len=2048, batch=1
                ),
            }
            for spec in specs
        ]

    if args.mode in ("pilot", "both"):
        if args.steps < 400:
            print("uyari: --steps 400'un altinda; eleme icin yetersiz", flush=True)
        specs = build_pilot_candidates(args.pilot_target)
        print(
            f"\npilot hedefi: {args.pilot_target:,} | {len(specs)} aday | "
            f"seed {args.seed} | {args.steps} adim | seq {args.seq} batch {args.batch}",
            flush=True,
        )
        vocab = Vocab.load(VOCAB_PATH)
        bytes_lut = byte_lookup(vocab, ModelConfig(d_model=64, n_layers=1, n_heads=1,
                                                  ffn_dim=64).vocab_size)
        paths = pick_shard_paths(args.data_dir, args.shards)
        fingerprint = fingerprint_of_vocab(VOCAB_PATH)
        shards = [load_shard(path, expected_fingerprint=fingerprint) for path in paths]
        train_shards, val_shards = split_train_validation(shards, args.val_tokens, args.seq)
        print(
            f"veri: {len(paths)} shard ({args.data_dir}) | dogrulama: "
            f"{sum(len(s) for s in val_shards)} token | eval seed {args.eval_seed}",
            flush=True,
        )
        rows: list[dict] = []
        for spec in specs:
            row = run_variant(
                spec, args.seed, args, train_shards, val_shards, bytes_lut
            )
            rows.append(row)
            print(
                f"[{len(rows)}/{len(specs)}] {spec.family} d{spec.cfg.d_model} "
                f"L{spec.cfg.n_layers} f{spec.cfg.ffn_dim} params={row['params']:,} "
                f"bpb={row['bpb']:.4f} sure={row['seconds']:.1f}s",
                flush=True,
            )
        print_pilot_table(rows)
        payload["pilot"] = rows

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payload, indent=1, default=str), encoding="utf-8"
        )
    print("\nPARAM_MOBILELLM_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
