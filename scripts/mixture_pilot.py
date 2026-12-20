"""Karisim pilotu: ayni token butcesinde dil/kategori karisimlarini CPU'da karsilastir.

Amac: V7 havuzunun dil/kategori kirilimindan uretilen karisim tariflerini
(``bozkurt.dataset.mixture.MIXTURES``) kucuk bir modelle ayni token butcesinde
egitip TR ve EN holdout'unda AYRI BPB olcmek. Bu bir *mekanik* pilottur: tek
seed, az adim, kucuk model. Sonuclar yon bilgisidir; 150M kalitesinin kaniti
degildir.

Karisimlar:
- natural: havuzun dogal dagilimi (agirlik yok)
- tr_en_50_50 / tr_en_60_40: dil hedefi; kategori oranlari dil icinde dogal
- balanced_math_code: TR/EN 50/50 + matematik ve kod 3x

Veri: ``data/tokenized_v7/<dil>/<kategori>`` altindan kova basina ilk
``--shards-per-bucket`` shard. Her shard'in son ``--val-tokens`` tokeni
dogrulamaya ayrilir; dogrulama dil bazinda gruplanir ve TR/EN icin ayri BPB
hesaplanir. Sozluk: ``data/v6_tokenizer/final_bpe_16k.vocab`` (parmak izi
shard basligiyla dogrulanir).

Butce: seq 128, batch 2, --steps adim (varsayilan 500) -> her karisim icin
ayni token sayisi. Model ve baslangic agirliklari her karisimda ayni seed ile
kurulur; egitim pencereleri karisima gore degisir (bu zaten deneyin konusudur).
Dogrulama pencereleri sabit --eval-seed ile cekilir.

Kullanim:
  python scripts/mixture_pilot.py
  python scripts/mixture_pilot.py --steps 400 --threads 3
  python scripts/mixture_pilot.py --mixtures natural tr_en_60_40 --json-out C:\\tmp\\mix.json

GPU kullanilmaz: cihaz her zaman CPU'dur; torch.cuda'ya dokunulmaz.
"""

import argparse
import json
import math
import sys
import time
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
from bozkurt.dataset.mixture import (  # noqa: E402
    MIXTURES,
    Bucket,
    MixturePlan,
    load_manifest,
    plan_mixture,
    profile_from_final_index,
    weights_for_shards,
)
from bozkurt.dataset.vocab import BOS_ID, EOS_ID, PAD_ID, UNK_ID  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402

VOCAB_PATH = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"
DEFAULT_DATA_DIR = ROOT / "data" / "tokenized_v7"
DEFAULT_INDEX = ROOT / "data" / "v7_index" / "final_index_v7_main.json"


# --- Veri -----------------------------------------------------------------------

def pick_shard_paths(data_dir: Path, per_bucket: int) -> dict[Bucket, list[Path]]:
    """Her (dil, kategori) kovasi icin ilk N shard."""
    groups: dict[Bucket, list[Path]] = {}
    for lang_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for category_dir in sorted(p for p in lang_dir.iterdir() if p.is_dir()):
            paths = sorted(category_dir.rglob("*.btok"))[:per_bucket]
            if paths:
                groups[(lang_dir.name, category_dir.name)] = paths
    if not groups:
        raise ValueError(f"{data_dir} altinda shard yok")
    return groups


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


def realized_bucket_share(
    shards: list[TokenShard], bucket_of_shard: list[Bucket],
    shard_weights: list[float], seq_len: int,
) -> dict[Bucket, float]:
    """TokenBatcher'in pencere sayisi tabanli ornekleme payi (analitik)."""
    mass: dict[Bucket, float] = {}
    for shard, bucket, extra in zip(shards, bucket_of_shard, shard_weights):
        mass[bucket] = mass.get(bucket, 0.0) + (len(shard) - seq_len) * extra
    total = sum(mass.values())
    return {bucket: value / total for bucket, value in mass.items()}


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
    """(val loss nat/token, BPB) tek bir dil holdout'unda."""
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


def run_mixture(
    name: str,
    plan: MixturePlan,
    cfg: ModelConfig,
    args: argparse.Namespace,
    train_shards: list[TokenShard],
    bucket_of_shard: list[Bucket],
    val_by_lang: dict[str, list[TokenShard]],
    bytes_lut: np.ndarray,
) -> dict:
    shard_weights = weights_for_shards(plan, bucket_of_shard)
    realized = realized_bucket_share(train_shards, bucket_of_shard, shard_weights, args.seq)

    torch.manual_seed(args.seed)
    model = CausalTransformer(cfg)
    actual_params = model.parameter_count()
    if actual_params != cfg.parameter_count:
        raise RuntimeError(
            f"parametre uyusmazligi: analitik {cfg.parameter_count}, gercek {actual_params}"
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    batcher = TokenBatcher(
        train_shards, args.seq, args.batch, mode="stream", seed=args.seed,
        shard_weights=shard_weights,
    )
    warmup = max(1, int(args.steps * args.warmup_frac))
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

    per_lang = {}
    for lang, shards in val_by_lang.items():
        val_loss, bpb = evaluate(
            model, shards, args.seq, args.batch, args.val_batches,
            args.eval_seed, bytes_lut,
        )
        per_lang[lang] = {"val_loss": val_loss, "bpb": bpb}
    macro_bpb = float(np.mean([row["bpb"] for row in per_lang.values()]))
    return {
        "mixture": name,
        "params": actual_params,
        "steps": args.steps,
        "tokens": args.steps * args.seq * args.batch,
        "train_loss": round(float(np.mean(losses[-5:])), 4),
        "planned_language_share": plan.expected_language_share(),
        "realized_language_share": {
            lang: sum(share for (bucket_lang, _), share in realized.items() if bucket_lang == lang)
            for lang in {lang for lang, _ in realized}
        },
        "realized_bucket_share": {f"{lang}/{category}": share
                                  for (lang, category), share in realized.items()},
        "capped": sorted(f"{lang}/{category}" for (lang, category), v in plan.capped.items() if v),
        "per_language": per_lang,
        "macro_bpb": macro_bpb,
        "seconds": seconds,
    }


# --- Ozet -----------------------------------------------------------------------

def print_report(results: list[dict], languages: list[str]) -> None:
    header = "| karisim | params | adim | token | train loss |"
    for lang in languages:
        header += f" {lang.upper()} BPB |"
    header += " makro BPB | planli dil payi | sure (s) |"
    print(header)
    print("|---|---:|---:|---:|---:|" + "---:|" * len(languages) + "---:|---|---:|")
    for row in results:
        lang_cells = "".join(
            f" {row['per_language'][lang]['bpb']:.4f} |"
            if lang in row["per_language"] else " - |"
            for lang in languages
        )
        planned = ", ".join(
            f"{lang} {share:.2f}" for lang, share in sorted(row["planned_language_share"].items())
        )
        print(
            f"| {row['mixture']} | {row['params']:,} | {row['steps']} | {row['tokens']:,} | "
            f"{row['train_loss']:.4f} |{lang_cells} {row['macro_bpb']:.4f} | "
            f"{planned} | {row['seconds']:.1f} |"
        )
    # Eslesmis fark: natural referans, dil bazinda.
    reference = next((row for row in results if row["mixture"] == "natural"), None)
    if reference is not None:
        print("\nEslesmis fark (BPB, natural'a gore; ayni seed, ayni adim):")
        for row in results:
            if row is reference:
                continue
            parts = []
            for lang in languages:
                if lang in row["per_language"] and lang in reference["per_language"]:
                    delta = (
                        row["per_language"][lang]["bpb"]
                        - reference["per_language"][lang]["bpb"]
                    )
                    parts.append(f"{lang.upper()} {delta:+.4f}")
            print(f"- {row['mixture']}: " + ", ".join(parts))


# --- Ana akis -------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Karisim karsilastirmasi: ayni token butcesi, ayri TR/EN BPB (CPU)"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX,
                        help="dil/kategori token kirilimi icin final index manifesti")
    parser.add_argument("--shards-per-bucket", type=int, default=2)
    parser.add_argument("--val-tokens", type=int, default=4096,
                        help="her shard'in sonundan dogrulamaya ayrilan token")
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=500, help="karisim basina adim")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--eval-seed", type=int, default=10_128,
                        help="dogrulama pencereleri; kosu seed'inden bagimsiz")
    parser.add_argument("--threads", type=int, default=3,
                        help="torch thread (paylasilan CPU; varsayilan 3)")
    parser.add_argument("--max-repeat", type=float, default=4.0,
                        help="bir kovanin havuzunun en fazla kac kati orneklenebilir")
    parser.add_argument("--mixtures", nargs="+", default=None,
                        choices=sorted(MIXTURES))
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps < 400:
        print("uyari: --steps 400'un altinda; sonuclar yon bilgisinden oteye gitmez",
              flush=True)
    torch.set_num_threads(max(1, args.threads))

    profile = profile_from_final_index(load_manifest(args.index))
    groups = pick_shard_paths(args.data_dir, args.shards_per_bucket)
    missing = sorted(set(profile) - set(groups))
    if missing:
        raise SystemExit(f"shard bulunamayan kovalar: {missing}")

    fingerprint = fingerprint_of_vocab(VOCAB_PATH)
    train_shards: list[TokenShard] = []
    bucket_of_shard: list[Bucket] = []
    val_by_lang: dict[str, list[TokenShard]] = {}
    for bucket, paths in groups.items():
        shards = [load_shard(path, expected_fingerprint=fingerprint) for path in paths]
        train, validation = split_train_validation(shards, args.val_tokens, args.seq)
        train_shards += train
        bucket_of_shard += [bucket] * len(train)
        val_by_lang.setdefault(bucket[0], []).extend(validation)

    vocab = Vocab.load(VOCAB_PATH)
    cfg = ModelConfig(
        d_model=128, n_layers=4, n_heads=2, ffn_dim=352, max_seq_len=args.seq
    )
    bytes_lut = byte_lookup(vocab, cfg.vocab_size)
    # Hedef manifestten, agirlik cozumu ise gercekten orneklenebilir pilot
    # havuzundan: boylece karisim pilotta da hedef payla kosar.
    pilot_counts: dict[Bucket, int] = {}
    for shard, bucket in zip(train_shards, bucket_of_shard):
        pilot_counts[bucket] = pilot_counts.get(bucket, 0) + max(0, len(shard) - args.seq)

    names = args.mixtures or list(MIXTURES)
    print(
        f"veri: {len(groups)} kova, kova basina {args.shards_per_bucket} shard, "
        f"{len(train_shards)} egitim shard'i | dogrulama: "
        + ", ".join(f"{lang} {len(shards)} shard" for lang, shards in sorted(val_by_lang.items())),
        flush=True,
    )
    print(
        f"model: {cfg.parameter_count:,} parametre (d{cfg.d_model} L{cfg.n_layers} "
        f"ffn{cfg.ffn_dim}) | {args.steps} adim, seq {args.seq}, batch {args.batch}, "
        f"seed {args.seed}, eval seed {args.eval_seed}, {args.threads} thread",
        flush=True,
    )
    print("\nKarisim planlari (hedef -> pilot havuzunda beklenen dil payi):", flush=True)
    plans: dict[str, MixturePlan] = {}
    for name in names:
        plan = plan_mixture(
            profile, MIXTURES[name], max_repeat=args.max_repeat, available=pilot_counts
        )
        plans[name] = plan
        target_lang: dict[str, float] = {}
        for (lang, _category), share in plan.target_share.items():
            target_lang[lang] = target_lang.get(lang, 0.0) + share
        expected = plan.expected_language_share()
        capped = sorted(f"{lang}/{cat}" for (lang, cat), v in plan.capped.items() if v)
        print(
            "- " + name + ": hedef "
            + ", ".join(f"{lang} {value:.3f}" for lang, value in sorted(target_lang.items()))
            + " -> beklenen "
            + ", ".join(f"{lang} {value:.3f}" for lang, value in sorted(expected.items()))
            + (f" | cap: {capped}" if capped else ""),
            flush=True,
        )

    results: list[dict] = []
    for name in names:
        started = time.perf_counter()
        row = run_mixture(
            name, plans[name], cfg, args,
            train_shards, bucket_of_shard, val_by_lang, bytes_lut,
        )
        results.append(row)
        print(
            f"[{len(results)}/{len(names)}] {name} "
            f"bpb(TR)={row['per_language'].get('tr', {}).get('bpb', float('nan')):.4f} "
            f"bpb(EN)={row['per_language'].get('en', {}).get('bpb', float('nan')):.4f} "
            f"sure={row['seconds']:.1f}s (toplam {time.perf_counter() - started:.1f}s)",
            flush=True,
        )

    languages = sorted({lang for row in results for lang in row["per_language"]})
    print()
    print_report(results, languages)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "settings": vars(args) | {
                        "data_dir": str(args.data_dir), "index": str(args.index),
                    },
                    "profile_tokens": {f"{lang}/{cat}": n
                                       for (lang, cat), n in sorted(profile.items())},
                    "results": results,
                },
                indent=1,
                default=str,
            ),
            encoding="utf-8",
        )
    print("\nMIXTURE_PILOT_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
