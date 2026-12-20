"""Parametre dagilimi taramasi: ayni parametre butcesinde CPU kisa egitim.

Amac: toplam parametre butcesi sabitken parametrelerin nereye gittigini
tarama: genis/sig vs dar/derin (d_model x n_layers), dikkat baslik boyutu
(head_dim), QKV bas orani (n_kv_heads), FFN genisletme orani (ffn_dim/d_model)
ve gomme payi (vocab_size 16.384 sabit).

Protokol (tum varyantlarda ayni):
- Veri: data/tokenized_v7 icinden ilk --shards shard; her shard'in son
  --val-tokens tokeni dogrulamaya ayrilir. Sozluk:
  data/v6_tokenizer/final_bpe_16k.vocab (shard parmak iziyle dogrulanir).
- Butce: seq 128, batch 2, --steps adim (en az 300), --seeds kadar seed
  (en az 3). Ayni seed'de tum varyantlar ayni veri sirasini ve ayni
  baslangic agirliklarini gorur. Dogrulama penceresi seed'den bagimsizdir
  (sabit --eval-seed) ki karsilastirma eslesmis olsun.
- BPB: sozlukten token basina GERCEK UTF-8 bayt uzunlugu (BOS/EOS/PAD
  haric; UNK 1 bayt) ile toplam nat / toplam bayt / ln2.
- Parametre butcesi: hedefe en yakin ffn_dim (16'nin kati) secilir; her
  varyantin gercek parametre sayisi tabloda raporlanir.

Kullanim:
  python scripts/param_alloc_sweep.py --budget 3m
  python scripts/param_alloc_sweep.py --budget 6m --steps 400 --seeds 17 23 29
  python scripts/param_alloc_sweep.py --budget 3m --json-out C:\\tmp\\sweep.json

GPU kullanilmaz: cihaz her zaman CPU'dur; torch.cuda'ya dokunulmaz.
"""

import argparse
import json
import math
import statistics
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
BUDGETS = {"3m": 3_000_000, "6m": 6_000_000}


# --- Varyant tanimlari -----------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    name: str
    axis: str
    cfg: ModelConfig
    note: str = ""


def _cfg(d_model: int, n_layers: int, head_dim: int, ffn_dim: int,
         n_kv_heads: int | None = None, seq_len: int = 128) -> ModelConfig:
    return ModelConfig(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=d_model // head_dim,
        ffn_dim=ffn_dim,
        n_kv_heads=n_kv_heads,
        max_seq_len=seq_len,
    )


def tune_ffn(d_model: int, n_layers: int, head_dim: int, target: int,
             n_kv_heads: int | None = None, step: int = 16) -> int:
    """Hedef parametre butcesine en yakin ffn_dim (step'in kati)."""
    probe = _cfg(d_model, n_layers, head_dim, step, n_kv_heads)
    fixed = probe.parameter_count - n_layers * 3 * d_model * step
    ideal = (target - fixed) / (3 * d_model * n_layers)
    ffn = int(round(ideal / step) * step)
    return max(step, ffn)


def shape_specs(target: int, shapes: list[tuple[int, int, int]]) -> list[Spec]:
    """d_model x n_layers: ayni butcede genis/sig vs dar/derin."""
    specs = []
    for d_model, n_layers, head_dim in shapes:
        ffn = tune_ffn(d_model, n_layers, head_dim, target)
        specs.append(
            Spec(
                name=f"shape_d{d_model}_L{n_layers}",
                axis="shape",
                cfg=_cfg(d_model, n_layers, head_dim, ffn),
            )
        )
    return specs


def head_dim_specs(target: int, d_model: int, n_layers: int,
                   head_dims: list[int]) -> list[Spec]:
    """Ayni d_model/katman; yalnizca head_dim (ve dolayisiyla n_heads) degisir."""
    ffn = tune_ffn(d_model, n_layers, 64, target)
    return [
        Spec(
            name=f"hdim_{head_dim}",
            axis="head_dim",
            cfg=_cfg(d_model, n_layers, head_dim, ffn),
        )
        for head_dim in head_dims
    ]


def kv_specs(target: int, d_model: int, n_layers: int, head_dim: int,
             kv_heads: list[int]) -> list[Spec]:
    """Ayni d_model/katman/head_dim; n_kv_heads degisir, ffn butceyi dengeler."""
    specs = []
    for n_kv in kv_heads:
        if (d_model // head_dim) % n_kv != 0:
            continue
        ffn = tune_ffn(d_model, n_layers, head_dim, target, n_kv_heads=n_kv)
        specs.append(
            Spec(
                name=f"kv_{n_kv}",
                axis="qkv",
                cfg=_cfg(d_model, n_layers, head_dim, ffn, n_kv_heads=n_kv),
            )
        )
    return specs


def ffn_ratio_specs(target: int, d_model: int, head_dim: int,
                    ratios: list[int], max_layers: int) -> list[Spec]:
    """Sabit d_model'de ffn orani; butceyi tutturmak icin katman sayisi aranir."""
    specs = []
    for ratio in ratios:
        ffn = d_model * ratio
        best: tuple[int, int, ModelConfig] | None = None
        for n_layers in range(1, max_layers + 1):
            cfg = _cfg(d_model, n_layers, head_dim, ffn)
            err = abs(cfg.parameter_count - target)
            if best is None or err < best[0]:
                best = (err, n_layers, cfg)
        assert best is not None
        specs.append(
            Spec(name=f"ffn_r{ratio}", axis="ffn", cfg=best[2],
                 note=f"butce icin L={best[1]}")
        )
    return specs


def signature(cfg: ModelConfig) -> tuple[int, ...]:
    return (
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.ffn_dim,
        cfg.effective_n_kv_heads,
    )


def dedupe(specs: list[Spec]) -> tuple[list[Spec], dict[str, str]]:
    """Ayni mimariyi iki kez kosma: sonraki adlar ilkine takma ad olur."""
    unique: list[Spec] = []
    seen: dict[tuple[int, ...], str] = {}
    aliases: dict[str, str] = {}
    for spec in specs:
        sig = signature(spec.cfg)
        if sig in seen:
            aliases[spec.name] = seen[sig]
        else:
            seen[sig] = spec.name
            unique.append(spec)
    return unique, aliases


SHAPES = {
    "3m": [(64, 24, 32), (96, 11, 32), (128, 5, 64), (160, 2, 32)],
    "6m": [(96, 24, 32), (128, 12, 64), (192, 7, 64), (256, 3, 64), (320, 1, 64)],
}
KV_GRID = {"3m": (128, 5, 32, [1, 2, 4]), "6m": (256, 3, 32, [1, 2, 4, 8])}
HDIM_GRID = {"3m": (128, 5), "6m": (256, 3)}
FFN_GRID = {"3m": (128, 64), "6m": (128, 64)}
REFERENCES = {"shape": "auto", "head_dim": "hdim_64", "qkv": "auto", "ffn": "ffn_r4"}


def build_variants(budget: str, target: int, max_layers: int) -> tuple[list[Spec], dict[str, str]]:
    specs: list[Spec] = []
    specs += shape_specs(target, SHAPES[budget])
    d_model, n_layers = HDIM_GRID[budget]
    specs += head_dim_specs(target, d_model, n_layers, [32, 64, 128])
    d_model, n_layers, head_dim, kv_heads = KV_GRID[budget]
    specs += kv_specs(target, d_model, n_layers, head_dim, kv_heads)
    d_model, head_dim = FFN_GRID[budget]
    specs += ffn_ratio_specs(target, d_model, head_dim, [2, 3, 4, 8], max_layers)
    return dedupe(specs)


# --- FLOP tahmini ---------------------------------------------------------------

def causal_pairs(seq_len: int) -> int:
    return seq_len * (seq_len + 1) // 2


def estimate_flops_per_step(cfg: ModelConfig, seq_len: int, batch: int) -> float:
    """6*N*T (agirlik matmulleri) + 12*d_model*pairs*L (QK^T + AV skorlari)."""
    tokens = seq_len * batch
    attention = 12.0 * cfg.d_model * causal_pairs(seq_len) * cfg.n_layers
    return 6.0 * cfg.parameter_count * tokens + attention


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
    eval_seed: int,
    bytes_lut: np.ndarray,
) -> tuple[float, float]:
    """(val loss nat/token, BPB). Sabit eval_seed: her kosu ayni pencereler."""
    model.eval()
    batcher = TokenBatcher(val_shards, seq_len, batch, mode="stream", seed=eval_seed)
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
    batcher = TokenBatcher(
        train_shards, args.seq, args.batch, mode="stream", seed=seed
    )
    warmup = max(1, int(args.steps * args.warmup_frac))
    started = time.perf_counter()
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
    seconds = time.perf_counter() - started
    val_loss, bpb = evaluate(
        model, val_shards, args.seq, args.batch, args.val_batches,
        args.eval_seed, bytes_lut,
    )
    embedding = cfg.vocab_size * cfg.d_model
    return {
        "variant": spec.name,
        "axis": spec.axis,
        "seed": seed,
        "params": cfg.parameter_count,
        "embedding_share": embedding / cfg.parameter_count,
        "flops_per_step": estimate_flops_per_step(cfg, args.seq, args.batch),
        "steps": args.steps,
        "tokens": args.steps * args.seq * args.batch,
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "head_dim": cfg.head_dim,
        "n_kv_heads": cfg.effective_n_kv_heads,
        "ffn_dim": cfg.ffn_dim,
        "ffn_ratio": cfg.ffn_dim / cfg.d_model,
        "val_loss": val_loss,
        "bpb": bpb,
        "seconds": seconds,
    }


# --- Ozet -----------------------------------------------------------------------

def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def aggregate(runs: list[dict], specs: list[Spec], aliases: dict[str, str],
              target: int, references: dict[str, str] | None = None) -> dict:
    references = REFERENCES | (references or {})
    by_variant: dict[str, list[dict]] = {}
    for run in runs:
        by_variant.setdefault(run["variant"], []).append(run)
    summary = {}
    for name, group in by_variant.items():
        losses = [run["val_loss"] for run in group]
        bpbs = [run["bpb"] for run in group]
        secs = [run["seconds"] for run in group]
        loss_mean, loss_std = mean_std(losses)
        bpb_mean, bpb_std = mean_std(bpbs)
        sec_mean, _ = mean_std(secs)
        first = group[0]
        summary[name] = {
            "axis": first["axis"],
            "params": first["params"],
            "embedding_share": first["embedding_share"],
            "flops_per_step": first["flops_per_step"],
            "d_model": first["d_model"],
            "n_layers": first["n_layers"],
            "n_heads": first["n_heads"],
            "head_dim": first["head_dim"],
            "n_kv_heads": first["n_kv_heads"],
            "ffn_dim": first["ffn_dim"],
            "ffn_ratio": first["ffn_ratio"],
            "val_loss_mean": loss_mean,
            "val_loss_std": loss_std,
            "bpb_mean": bpb_mean,
            "bpb_std": bpb_std,
            "seconds_mean": sec_mean,
        }
    # Eksen ici eslesmis farklar (ayni seed'de ayni veri sirasi ve init).
    axes: dict[str, list[str]] = {}
    for name, row in summary.items():
        axes.setdefault(row["axis"], []).append(name)
    paired = {}
    for axis, names in axes.items():
        reference = references.get(axis, "auto")
        if reference == "auto":
            ordered = sorted(names, key=lambda n: summary[n]["params"])
            reference = ordered[len(ordered) // 2]
        # Takma adlar kosulmadi; referans gercek kosuya cozulur.
        while reference in aliases:
            reference = aliases[reference]
        if reference not in summary:
            continue
        per_seed: dict[int, dict[str, float]] = {}
        for run in runs:
            per_seed.setdefault(run["seed"], {})[run["variant"]] = run["bpb"]
        rows = []
        for name in names:
            if name == reference:
                continue
            deltas = [
                values[name] - values[reference]
                for values in per_seed.values()
                if name in values and reference in values
            ]
            if not deltas:
                continue
            delta_mean, delta_std = mean_std(deltas)
            same_sign = all(d > 0 for d in deltas) or all(d < 0 for d in deltas)
            distinguishable = (
                len(deltas) >= 3 and same_sign and abs(delta_mean) > delta_std
            )
            rows.append({
                "variant": name,
                "reference": reference,
                "delta_bpb_mean": delta_mean,
                "delta_bpb_std": delta_std,
                "deltas": deltas,
                "verdict": "ayirt edilebilir" if distinguishable else "ayirt edilemez",
            })
        paired[axis] = {"reference": reference, "rows": rows}
    return {
        "target": target,
        "variants": summary,
        "aliases": aliases,
        "paired": paired,
    }


def print_report(summary: dict, aliases: dict[str, str]) -> None:
    print("| varyant | eksen | d | L | bas | hd | kv | ffn | oran | params | gomme % | FLOP/adim | val loss | BPB | sure (s) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, row in summary["variants"].items():
        print(
            f"| {name} | {row['axis']} | {row['d_model']} | {row['n_layers']} | "
            f"{row['n_heads']} | {row['head_dim']} | {row['n_kv_heads']} | "
            f"{row['ffn_dim']} | {row['ffn_ratio']:.2f} | {row['params']:,} | "
            f"{100 * row['embedding_share']:.1f} | {row['flops_per_step']:.3e} | "
            f"{row['val_loss_mean']:.4f} +- {row['val_loss_std']:.4f} | "
            f"{row['bpb_mean']:.4f} +- {row['bpb_std']:.4f} | "
            f"{row['seconds_mean']:.1f} |"
        )
    if aliases:
        print("\nTakma adlar (ayni mimari, tekrar kosulmadi):")
        for alias, original in aliases.items():
            print(f"- {alias} = {original}")
    print("\nEslesmis farklar (BPB, ayni seed'de referansa gore):")
    for axis, group in summary["paired"].items():
        print(f"\n[{axis}] referans: {group['reference']}")
        for row in group["rows"]:
            deltas = ", ".join(f"{d:+.4f}" for d in row["deltas"])
            print(
                f"- {row['variant']}: {row['delta_bpb_mean']:+.4f} "
                f"+- {row['delta_bpb_std']:.4f} ({deltas}) -> {row['verdict']}"
            )


# --- Ana akis -------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Esit parametre butcesinde parametre dagilimi taramasi (CPU)"
    )
    parser.add_argument("--budget", choices=sorted(BUDGETS), default="3m")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--val-tokens", type=int, default=4096,
                        help="her shard'in sonundan dogrulamaya ayrilan token")
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=400, help="varyant/seed basina adim")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 29])
    parser.add_argument("--eval-seed", type=int, default=10_128,
                        help="dogrulama pencereleri; kosu seed'inden bagimsiz")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.1)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-layers", type=int, default=24,
                        help="ffn orani ekseninde katman arama ust siniri")
    parser.add_argument("--axes", nargs="+", default=None,
                        choices=["shape", "head_dim", "qkv", "ffn"])
    parser.add_argument("--names", nargs="+", default=None,
                        help="yalniz bu varyantlar (takma adlar cozulur)")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps < 300:
        print("uyari: --steps 300'un altinda; sonuclar yon bilgisinden oteye gitmez",
              flush=True)
    if len(args.seeds) < 3:
        print("uyari: 3'ten az seed; farklar seed gurultusunden ayirt edilemez",
              flush=True)
    torch.set_num_threads(max(1, args.threads))
    target = BUDGETS[args.budget]
    specs, aliases = build_variants(args.budget, target, args.max_layers)
    if args.axes:
        specs = [spec for spec in specs if spec.axis in args.axes]
    if args.names:
        wanted = {aliases.get(name, name) for name in args.names}
        specs = [spec for spec in specs if spec.name in wanted]

    vocab = Vocab.load(VOCAB_PATH)
    bytes_lut = byte_lookup(vocab, ModelConfig(d_model=64, n_layers=1, n_heads=1,
                                              ffn_dim=64).vocab_size)
    paths = pick_shard_paths(args.data_dir, args.shards)
    fingerprint = fingerprint_of_vocab(VOCAB_PATH)
    shards = [load_shard(path, expected_fingerprint=fingerprint) for path in paths]
    train_shards, val_shards = split_train_validation(shards, args.val_tokens, args.seq)

    print(
        f"butce: {args.budget} (hedef {target:,}) | {len(specs)} benzersiz varyant | "
        f"seed {args.seeds} | {args.steps} adim | seq {args.seq} batch {args.batch}",
        flush=True,
    )
    print(
        f"veri: {len(paths)} shard ({args.data_dir}) | dogrulama: "
        f"{sum(len(s) for s in val_shards)} token, {args.val_batches} batch, "
        f"eval seed {args.eval_seed}",
        flush=True,
    )
    runs: list[dict] = []
    total = len(specs) * len(args.seeds)
    done = 0
    for spec in specs:
        for seed in args.seeds:
            started = time.perf_counter()
            run = run_variant(spec, seed, args, train_shards, val_shards, bytes_lut)
            runs.append(run)
            done += 1
            print(
                f"[{done}/{total}] {spec.name} seed={seed} "
                f"params={run['params']:,} val={run['val_loss']:.4f} "
                f"bpb={run['bpb']:.4f} sure={run['seconds']:.1f}s "
                f"(toplam {time.perf_counter() - started:.1f}s)",
                flush=True,
            )
    summary = aggregate(
        runs, specs, aliases, target,
        {"qkv": f"kv_{max(KV_GRID[args.budget][3])}"},
    )
    print()
    print_report(summary, aliases)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "settings": vars(args) | {"data_dir": str(args.data_dir)},
                    "runs": runs,
                    "summary": summary,
                },
                indent=1,
                default=str,
            ),
            encoding="utf-8",
        )
    print("\nPARAM_ALLOC_SWEEP_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
