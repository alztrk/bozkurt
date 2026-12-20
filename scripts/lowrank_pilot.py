"""Dusuk dereceli optimizer pilotu (CPU, V7 verisi, esit token butcesi).

Karsilastirma: full-rank AdamW vs GaLore vs ReLoRA vs APOLLO vs LISA.
Ayni model, ayni veri, ayni token butcesi ve ayni seed ile; en az iki rank
(varsayilan 8 ve 32), >=300 adim ve >=3 seed onerilir.

Metrikler: val loss (nat/token), gercek UTF-8 BPB (metin tokenlarinda toplam
nat / toplam bayt / ln2), optimizer state byte (teorik + olculen, govde ve
toplam) ve sure.

Dusuk rank yalnizca govde matrislerine uygulanir; gomme/head (tied) ve 1B
parametreler her kolda tam AdamW ile guncellenir. Alt uzay guncellemesi
sqrt(d/r) ile olceklenir (--no-subspace-norm ile kapatilir) ki rank 8/32 ve
tam-rank AdamW ayni adim buyuklugunde karsilastirilsin.

GPU KULLANILMAZ: cihaz her zaman CPU'dur; torch.cuda'ya dokunulmaz.
GPU VRAM olcumu yapilmaz (bu ortamda GPU baska bir is icin ayrilmistir);
optimizer state boyutu teorik olarak da raporlanir.

Kullanim:
  python scripts/lowrank_pilot.py --steps 300 --seeds 3 --ranks 8 32
  python scripts/lowrank_pilot.py --methods galore lisa --steps 50 --json-out out.json

Veri: data/tokenized_v7 altindan ilk N shard; her shard'in son --val-tokens
tokeni dogrulamaya ayrilir. Sozluk: data/v6_tokenizer/final_bpe_16k.vocab.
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
from bozkurt.dataset import TokenBatcher, Vocab, fingerprint_of_vocab, load_shard  # noqa: E402
from bozkurt.dataset.btid import TokenShard  # noqa: E402
from bozkurt.dataset.vocab import BOS_ID, EOS_ID, PAD_ID, UNK_ID  # noqa: E402
from bozkurt.lowrank_optim import (  # noqa: E402
    APOLLOAdamW,
    GaLoreAdamW,
    LISAAdamW,
    ReLoRAAdamW,
)
from bozkurt.model.transformer import CausalTransformer  # noqa: E402

VOCAB_PATH = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"
DEFAULT_DATA_DIR = ROOT / "data" / "tokenized_v7" / "en" / "general"
METHODS = ("adamw", "galore", "relora", "apollo", "lisa")


# --- Kucuk model -----------------------------------------------------------------

def pilot_config(seq_len: int) -> ModelConfig:
    """d_model 96, 2 katman, 2 baslik (head_dim 48), ffn 264 (~1.8M parametre)."""
    return ModelConfig(
        d_model=96,
        n_layers=2,
        n_heads=2,
        ffn_dim=264,
        max_seq_len=seq_len,
    )


# --- Veri -------------------------------------------------------------------------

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
        train.append(TokenShard(shard.path, shard.tokens[: len(shard) - take],
                                shard.vocab_size, shard.fingerprint))
        validation.append(TokenShard(shard.path, shard.tokens[len(shard) - take:],
                                     shard.vocab_size, shard.fingerprint))
    return train, validation


# --- LR programi ve degerlendirme --------------------------------------------------

def lr_at(step: int, steps: int, base_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate(
    model: CausalTransformer,
    val_shards: list[TokenShard],
    seq_len: int,
    batch: int,
    val_batches: int,
    seed: int,
    bytes_lut: np.ndarray,
) -> tuple[float, float]:
    """(val loss nat/token, gercek UTF-8 BPB). Ayni seed her varyantta ayni pencere."""
    model.eval()
    batcher = TokenBatcher(val_shards, seq_len, batch, mode="stream", seed=seed)
    total_nats = 0.0
    total_tokens = 0
    text_nats = 0.0
    text_bytes = 0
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


# --- Bellek muhasebesi --------------------------------------------------------------

def measured_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    """Optimizer state'teki tensorlerin gercek bayt toplami (AdamW dahil)."""
    if hasattr(optimizer, "state_bytes"):
        return int(optimizer.state_bytes())
    total = 0
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value):
                total += value.numel() * value.element_size()
    return total


def group_state_bytes(optimizer: torch.optim.Optimizer) -> list[int]:
    """Parametre grubu basina state bayti (grup 0 = govde / dusuk rank)."""
    totals = []
    for group in optimizer.param_groups:
        total = 0
        for p in group["params"]:
            for value in optimizer.state.get(p, {}).values():
                if torch.is_tensor(value):
                    total += value.numel() * value.element_size()
        totals.append(total)
    return totals


def theoretical_state_bytes(
    optimizer: torch.optim.Optimizer, model: CausalTransformer
) -> int:
    """Sekil/ranktan beklenen state bayti.

    AdamW icin 8 B/parametre (m, v) + parametre basina 0-dim `step` skaleri
    (torch bunu ayri bir tensor olarak tutar).
    """
    if hasattr(optimizer, "theoretical_state_bytes"):
        return int(optimizer.theoretical_state_bytes())
    params = list(model.parameters())
    return 8 * sum(p.numel() for p in params) + 4 * len(params)


# --- Optimizer kurulumu -------------------------------------------------------------

def split_param_groups(model: CausalTransformer) -> tuple[list, list]:
    """(govde 2B matrisleri, geri kalan: gomme/head + 1B).

    Gomme/head dusuk dereceli izdusum icin en zor durumdur: 16384 satirlik
    bir matriste rastgele r boyutlu alt uzay, gradyanin satir uzayini
    yakalayamaz. GaLore uygulamalarinda da gomme genelde tam AdamW'de
    birakilir; burada da oyle yapilir (dusuk rank yalnizca govde).
    """
    embed_id = id(model.token_embedding.weight)
    lowrank, rest = [], []
    for name, p in model.named_parameters():
        is_embed = id(p) == embed_id or name.endswith("token_embedding.weight")
        if p.ndim == 2 and min(p.shape) > 1 and not is_embed:
            lowrank.append(p)
        else:
            rest.append(p)
    return lowrank, rest


def build_optimizer(
    method: str, rank: int | None, model: CausalTransformer, args: argparse.Namespace
) -> torch.optim.Optimizer:
    common = dict(
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
    lowrank, rest = split_param_groups(model)
    groups = [{"params": lowrank}, {"params": rest, "use_lowrank": False}]
    if method == "adamw":
        return torch.optim.AdamW(groups, **common)
    if method == "galore":
        return GaLoreAdamW(groups, rank=rank,
                           update_proj_gap=args.refresh,
                           error_feedback=not args.no_error_feedback,
                           subspace_norm=not args.no_subspace_norm, **common)
    if method == "relora":
        # Faktorler kendi (buyuk) LR'siyle; gomme/1B grup normal AdamW LR'siyle.
        groups[1]["lr"] = args.lr
        return ReLoRAAdamW(groups, rank=rank,
                           merge_every=args.merge_every,
                           lr=args.relora_lr, betas=common["betas"],
                           weight_decay=args.weight_decay)
    if method == "apollo":
        return APOLLOAdamW(groups, rank=rank,
                           subspace_norm=not args.no_subspace_norm, **common)
    if method == "lisa":
        return LISAAdamW(groups, rank=rank,
                         update_proj_gap=args.refresh,
                         keep_frac=args.keep_frac,
                         subspace_norm=not args.no_subspace_norm, **common)
    raise ValueError(f"bilinmeyen yontem: {method}")


# --- Tek kosu ----------------------------------------------------------------------

def run_one(
    method: str,
    rank: int | None,
    seed: int,
    cfg: ModelConfig,
    train_shards: list[TokenShard],
    val_shards: list[TokenShard],
    bytes_lut: np.ndarray,
    args: argparse.Namespace,
) -> dict:
    torch.manual_seed(seed)
    model = CausalTransformer(cfg)
    optimizer = build_optimizer(method, rank, model, args)
    batcher = TokenBatcher(train_shards, args.seq, args.batch, mode="stream", seed=seed)
    warmup = max(1, int(args.steps * args.warmup_frac))
    method_lr = args.relora_lr if method == "relora" else args.lr
    for group in optimizer.param_groups:
        group["_lr_scale"] = group.get("lr", method_lr) / method_lr
    losses: list[float] = []
    model.train()
    started = time.perf_counter()
    for step in range(args.steps):
        lr = lr_at(step, args.steps, method_lr, warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["_lr_scale"]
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
        seed + args.seq, bytes_lut,
    )
    param_bytes = 4 * sum(p.numel() for p in model.parameters())
    state_measured = measured_state_bytes(optimizer)
    by_group = group_state_bytes(optimizer)
    record = {
        "method": method,
        "rank": rank,
        "seed": seed,
        "steps": args.steps,
        "seq": args.seq,
        "batch": args.batch,
        "tokens": args.steps * args.seq * args.batch,
        "params": cfg.parameter_count,
        "train_loss": round(float(np.mean(losses[-20:])), 4),
        "val_loss": round(val_loss, 4),
        "val_bpb": round(bpb, 4),
        "seconds": round(seconds, 2),
        "seconds_per_step": round(seconds / args.steps, 4),
        "optimizer_state_bytes_measured": state_measured,
        "optimizer_state_bytes_theoretical": theoretical_state_bytes(optimizer, model),
        "state_bytes_groups": by_group,
        "group_params": [sum(p.numel() for p in group["params"])
                         for group in optimizer.param_groups],
        "model_param_bytes": param_bytes,
        "state_over_param": round(state_measured / max(param_bytes, 1), 4),
    }
    del model, optimizer
    return record


# --- Ozet --------------------------------------------------------------------------

def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["method"], row["rank"]), []).append(row)
    summary = []
    for (method, rank), items in groups.items():
        def stats(key: str) -> tuple[float, float]:
            values = np.asarray([item[key] for item in items], dtype=np.float64)
            std = float(values.std(ddof=1)) if values.size > 1 else 0.0
            return float(values.mean()), std
        loss_mean, loss_std = stats("val_loss")
        bpb_mean, bpb_std = stats("val_bpb")
        sec_mean, sec_std = stats("seconds")
        summary.append({
            "method": method,
            "rank": rank,
            "seeds": len(items),
            "val_loss_mean": round(loss_mean, 4),
            "val_loss_std": round(loss_std, 4),
            "val_bpb_mean": round(bpb_mean, 4),
            "val_bpb_std": round(bpb_std, 4),
            "seconds_mean": round(sec_mean, 1),
            "seconds_std": round(sec_std, 1),
            "optimizer_state_bytes_measured": items[0]["optimizer_state_bytes_measured"],
            "optimizer_state_bytes_theoretical": items[0]["optimizer_state_bytes_theoretical"],
            "state_over_param": items[0]["state_over_param"],
            "body_state_bytes": items[0]["state_bytes_groups"][0],
            "body_param_bytes": 4 * items[0]["group_params"][0],
        })
    return summary


def print_summary(summary: list[dict]) -> None:
    print("\n| yontem | rank | seed | val loss | BPB | govde state B | toplam state B | state/param | sure s |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary:
        rank = "-" if row["rank"] is None else str(row["rank"])
        print(
            f"| {row['method']} | {rank} | {row['seeds']} | "
            f"{row['val_loss_mean']:.4f} +- {row['val_loss_std']:.4f} | "
            f"{row['val_bpb_mean']:.4f} +- {row['val_bpb_std']:.4f} | "
            f"{row['body_state_bytes']:,} | "
            f"{row['optimizer_state_bytes_measured']:,} | "
            f"{row['state_over_param']:.3f} | "
            f"{row['seconds_mean']:.1f} +- {row['seconds_std']:.1f} |",
            flush=True,
        )


# --- Ana akis ----------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dusuk dereceli optimizer pilotu (CPU)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--val-tokens", type=int, default=4096)
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--methods", nargs="+", default=list(METHODS),
                        choices=list(METHODS))
    parser.add_argument("--ranks", nargs="+", type=int, default=[8, 32])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--relora-lr", type=float, default=1e-2)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--refresh", type=int, default=100,
                        help="GaLore/LISA alt uzay yenileme araligi (adim)")
    parser.add_argument("--merge-every", type=int, default=100)
    parser.add_argument("--keep-frac", type=float, default=0.5)
    parser.add_argument("--no-error-feedback", action="store_true")
    parser.add_argument("--no-subspace-norm", action="store_true",
                        help="alt uzay guncellemesini sqrt(d/r) ile olcekleme")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    cfg = pilot_config(args.seq)

    vocab = Vocab.load(VOCAB_PATH)
    bytes_lut = byte_lookup(vocab, cfg.vocab_size)
    fingerprint = fingerprint_of_vocab(VOCAB_PATH)
    paths = sorted(args.data_dir.rglob("*.btok"))[: args.shards]
    if len(paths) < args.shards:
        raise SystemExit(f"{args.data_dir} altinda {args.shards} shard yok")
    shards = [load_shard(path, expected_fingerprint=fingerprint) for path in paths]
    train_shards, val_shards = split_train_validation(shards, args.val_tokens, args.seq)

    print(
        f"model: {cfg.parameter_count:,} parametre | veri: {len(paths)} shard "
        f"({args.data_dir}) | seq={args.seq} batch={args.batch} steps={args.steps} "
        f"seeds={args.seeds} ranks={args.ranks}",
        flush=True,
    )
    rows: list[dict] = []
    started = time.perf_counter()
    for method in args.methods:
        ranks: list[int | None] = [None] if method == "adamw" else list(args.ranks)
        for rank in ranks:
            for seed_offset in range(args.seeds):
                seed = args.seed + 1000 * seed_offset
                row = run_one(method, rank, seed, cfg, train_shards, val_shards,
                              bytes_lut, args)
                rows.append(row)
                rank_text = "-" if rank is None else str(rank)
                print(
                    f"[{method} r={rank_text} seed={seed}] "
                    f"val {row['val_loss']:.4f} | bpb {row['val_bpb']:.4f} | "
                    f"state {row['optimizer_state_bytes_measured']:,} B "
                    f"({row['state_over_param']:.3f}x param) | {row['seconds']:.1f}s",
                    flush=True,
                )
    summary = summarize(rows)
    print_summary(summary)
    print(f"TOPLAM {time.perf_counter() - started:.1f}s | LOWRANK_PILOT_TAMAM", flush=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"settings": {k: (str(v) if isinstance(v, Path) else v)
                                     for k, v in vars(args).items()},
                        "runs": rows, "summary": summary}, indent=1),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
