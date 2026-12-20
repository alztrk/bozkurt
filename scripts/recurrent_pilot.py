"""Yinelemeli alternatifler pilotu: RWKV-7 tarzi WKV-7 ve RG-LRU vs dense Transformer.

Amac: saf PyTorch yinelemeli bloklari (src/bozkurt/model/recurrent_alt.py) kendi
kodumuzla pilotlayip dense Transformer'a karsi adil karsilastirmak: ayni token
butcesi, ayni veri sirasi, ayni holdout, esitlenmis parametre sayisi ve coklu
seed. Bu bir *mekanik* pilottur; kucuk olcek, az adim, tek veri kategorisi.
Sonuclar yon bilgisidir, buyuk olcek kalitesinin kaniti degildir.

Kullanim:
  python scripts/recurrent_pilot.py                     # seq 128 (300 adim) + seq 512 (75 adim)
  python scripts/recurrent_pilot.py --seqs 128 --steps 50 --seeds 17
  python scripts/recurrent_pilot.py --variants dense rwkv7 --json-out recurrent.json

Varyantlar:
- dense: mevcut CausalTransformer (TransformerBlock, tam nedensel dikkat)
- rwkv7: RWKV-7 tarzi WKV-7 blogu (delta-rule + token-shift + Squared ReLU FFN)
- rglru: RG-LRU blogu (Griffin/Hawk skaler ozyinelemesi, Hawk gibi dikkatsiz)
- rglru_window: RG-LRU + yerel pencere dikkati (Griffin tarzi)

Adalet kurallari:
- Ayni veri: data/tokenized_v7 altindan ayni shard'lar, ayni seed'li
  TokenBatcher (varyantlar birebir ayni pencereleri gorur), her shard'in son
  --val-tokens tokeni dogrulamaya ayrilir (arch_pilot ile ayni protokol).
- Parametre esitleme: d_model ve ffn orani taramasindan hedefe (dense taban)
  en yakin konfigurasyon secilir (arch_pilot --match-params mantigi).
- BPB gercek UTF-8 bayt sayisindan: sozlukteki her tokenin cozulmus bayt
  uzunlugu (>0, ozel belirtecler haric) hedef tokenlarda toplanir;
  BPB = metin nat / metin bayt / ln2.

FLOP/adim tahmini (T = seq * batch token/adim):
    F = 6*N*T + F_yineleme + F_duzenek
- 6*N*T: agirlik matmulleri (ileri 2NT, geri ~2x ileri); N gercek parametre.
- RWKV-7 yinelemesi (baslik basina, dv=dk=head_dim, H baslik):
  ileri = H*(7*dv*dk + 2*dv) -> d_model uzerinden 7*d*head_dim + 2*d;
  k L2-normalize ~3*d; egitimde x3 (ileri + ~2x geri).
- RG-LRU yinelemesi (kanal basina skaler): ileri ~7*d (a*r, 1-a^2, sqrt,
  i*x, carpim, toplama); egitimde x3. Not: hizli tarama (chunked scan)
  uygulamasi daha fazla aritmetik yapar; burada adil karsilastirma icin
  *sirali ozyinelemenin* matematiksel maliyeti sayilir.
- Pencere dikkati: 12*pairs*d_model (arch_pilot ile ayni; QK^T + AV, x3).

GPU KULLANILMAZ: cihaz her zaman CPU'dur; torch.cuda'ya dokunulmaz
(baska bir ajan GPU'yu kullanabildigi icin bu pilot bilerek CPU'da kalir).
"""

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.config import ModelConfig, VOCAB_SIZE  # noqa: E402
from bozkurt.dataset import (  # noqa: E402
    TokenBatcher,
    Vocab,
    fingerprint_of_vocab,
    load_shard,
)
from bozkurt.dataset.btid import TokenShard  # noqa: E402
from bozkurt.dataset.vocab import BOS_ID, EOS_ID, PAD_ID, UNK_ID  # noqa: E402
from bozkurt.model.recurrent_alt import (  # noqa: E402
    RecurrentConfig,
    RecurrentDecoder,
)
from bozkurt.model.transformer import CausalTransformer  # noqa: E402

VOCAB_PATH = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"
DEFAULT_DATA_DIR = ROOT / "data" / "tokenized_v7" / "en" / "general"

VARIANTS = ("dense", "rwkv7", "rglru", "rglru_window")
D_MODEL_GRID = (64, 128, 192, 256, 320, 384)
# 1.0..4.0 arasi 1/8 adim: pencere dikkatli varyantin daha kucuk ffn ile
# esitlenebilmesi icin alt uc da taranir.
FFN_RATIOS = tuple(1.0 + 0.125 * index for index in range(25))
N_LAYERS = 4


# --- Konfigurasyon esitleme ------------------------------------------------------


def dense_base(seq_len: int) -> ModelConfig:
    """arch_pilot tabani: d_model 128, 4 katman, 2 baslik, ffn 352 (~2,9M)."""
    return ModelConfig(
        d_model=128,
        n_layers=N_LAYERS,
        n_heads=2,
        ffn_dim=352,
        max_seq_len=seq_len,
    )


def match_dense_budget(base: ModelConfig, target: int) -> ModelConfig:
    """d_model/ffn oranini tarayarak hedef parametreye en yakin dense konfig."""
    best, best_err = base, abs(base.parameter_count - target)
    for d_model in D_MODEL_GRID:
        n_heads = max(1, d_model // 64)
        for ratio in FFN_RATIOS:
            candidate = replace(
                base, d_model=d_model, n_heads=n_heads, ffn_dim=int(d_model * ratio)
            )
            err = abs(candidate.parameter_count - target)
            if err < best_err:
                best, best_err = candidate, err
    return best


def match_recurrent_budget(
    kind: str, target: int, window: int | None = None
) -> RecurrentConfig:
    """d_model/ffn oranini tarayarak hedef parametreye en yakin yinelemeli konfig.

    head_dim proje gelenegiyle 64'te tutulur (n_heads = d_model/64).
    """
    best: RecurrentConfig | None = None
    best_err = math.inf
    for d_model in D_MODEL_GRID:
        n_heads = max(1, d_model // 64)
        for ratio in FFN_RATIOS:
            candidate = RecurrentConfig(
                kind=kind,
                d_model=d_model,
                n_layers=N_LAYERS,
                ffn_dim=int(d_model * ratio),
                n_heads=n_heads,
                window=window if kind == "rglru_window" else None,
            )
            err = abs(candidate.parameter_count - target)
            if err < best_err:
                best, best_err = candidate, err
    assert best is not None
    return best


def build_model(name: str, dense_cfg: ModelConfig, rec_cfg: RecurrentConfig | None):
    if name == "dense":
        return CausalTransformer(dense_cfg)
    assert rec_cfg is not None
    return RecurrentDecoder(rec_cfg)


# --- FLOP tahmini ---------------------------------------------------------------


def causal_pairs(seq_len: int, window: int | None) -> int:
    """Nedensel maskede izin verilen (q, k) cifti sayisi (arch_pilot ile ayni)."""
    if window is None or window >= seq_len:
        return seq_len * (seq_len + 1) // 2
    return window * (window + 1) // 2 + (seq_len - window) * window


def estimate_flops_per_step(
    name: str,
    params: int,
    d_model: int,
    head_dim: int,
    seq_len: int,
    batch: int,
    window: int | None = None,
) -> float:
    """Bir egitim adiminin yaklasik FLOP'u (formul modul docstring'inde)."""
    tokens = seq_len * batch
    flops = 6.0 * params * tokens  # agirlik matmulleri
    if name == "dense":
        pairs = causal_pairs(seq_len, None)
        flops += 12.0 * pairs * d_model * N_LAYERS
    elif name == "rwkv7":
        per_token_layer = 7.0 * d_model * head_dim + 5.0 * d_model
        flops += 3.0 * per_token_layer * tokens * N_LAYERS
    else:  # rglru / rglru_window
        flops += 3.0 * 7.0 * d_model * tokens * N_LAYERS
        if name == "rglru_window" and window is not None:
            pairs = causal_pairs(seq_len, window)
            flops += 12.0 * pairs * d_model * N_LAYERS
    return flops


# --- Veri -----------------------------------------------------------------------


def pick_shard_paths(data_dir: Path, count: int) -> list[Path]:
    paths = sorted(data_dir.rglob("*.btok"))
    if len(paths) < count:
        raise ValueError(f"{data_dir} altinda {count} shard yok (bulunan {len(paths)})")
    return paths[:count]


def split_train_validation(
    shards: list[TokenShard], val_tokens: int, seq_len: int
) -> tuple[list[TokenShard], list[TokenShard]]:
    """Her shard'in son val_tokens tokeni dogrulamaya ayrilir (arch_pilot ile ayni)."""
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
    model: torch.nn.Module,
    val_shards: list[TokenShard],
    seq_len: int,
    batch: int,
    val_batches: int,
    seed: int,
    bytes_lut: np.ndarray,
) -> tuple[float, float]:
    """(val loss nat/token, BPB). Ayni seed her varyantta ayni pencereleri verir.

    BPB gercek UTF-8 bayt sayisindan: hedef tokenin cozulmus bayt uzunlugu
    toplanir (ozel belirtecler haric).
    """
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
    name: str,
    dense_cfg: ModelConfig,
    rec_cfg: RecurrentConfig | None,
    args: argparse.Namespace,
    train_shards: list[TokenShard],
    val_shards: list[TokenShard],
    bytes_lut: np.ndarray,
    seq_len: int,
    steps: int,
    seed: int,
) -> dict:
    torch.manual_seed(seed)
    model = build_model(name, replace(dense_cfg, max_seq_len=seq_len), rec_cfg)
    params = model.parameter_count() if hasattr(model, "parameter_count") else sum(
        p.numel() for p in model.parameters()
    )
    if rec_cfg is not None:
        assert params == rec_cfg.parameter_count, (
            f"parametre uyusmazligi ({name}): analitik {rec_cfg.parameter_count}, "
            f"gercek {params}"
        )
    head_dim = (
        dense_cfg.head_dim if name == "dense" else rec_cfg.head_dim  # type: ignore[union-attr]
    )
    window = rec_cfg.window if rec_cfg is not None else None
    flops_step = estimate_flops_per_step(
        name, params, dense_cfg.d_model if name == "dense" else rec_cfg.d_model,  # type: ignore[union-attr]
        head_dim, seq_len, args.batch, window,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    batcher = TokenBatcher(
        train_shards, seq_len, args.batch, mode="stream", seed=seed
    )
    warmup = max(1, int(steps * args.warmup_frac))
    started = time.perf_counter()
    losses: list[float] = []
    model.train()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, args.lr, warmup)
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
    train_seconds = time.perf_counter() - started
    val_loss, bpb = evaluate(
        model, val_shards, seq_len, args.batch, args.val_batches,
        seed + seq_len, bytes_lut,
    )
    return {
        "variant": name,
        "seq": seq_len,
        "seed": seed,
        "steps": steps,
        "tokens": steps * seq_len * args.batch,
        "params": params,
        "flops_per_step": flops_step,
        "train_loss": round(float(np.mean(losses[-5:])), 4),
        "val_loss": val_loss,
        "bpb": bpb,
        "seconds": train_seconds,
        "d_model": dense_cfg.d_model if name == "dense" else rec_cfg.d_model,  # type: ignore[union-attr]
        "ffn_dim": dense_cfg.ffn_dim if name == "dense" else rec_cfg.ffn_dim,  # type: ignore[union-attr]
        "window": window,
    }


# --- Ozet -----------------------------------------------------------------------


def summarize(runs: list[dict]) -> list[dict]:
    grouped: dict[tuple[int, str], list[dict]] = {}
    for run in runs:
        grouped.setdefault((run["seq"], run["variant"]), []).append(run)
    rows = []
    for (seq_len, variant), items in grouped.items():
        bpbs = [item["bpb"] for item in items]
        losses = [item["val_loss"] for item in items]
        seconds = [item["seconds"] for item in items]
        rows.append(
            {
                "seq": seq_len,
                "variant": variant,
                "params": items[0]["params"],
                "flops_per_step": items[0]["flops_per_step"],
                "steps": items[0]["steps"],
                "d_model": items[0]["d_model"],
                "ffn_dim": items[0]["ffn_dim"],
                "window": items[0]["window"],
                "seeds": len(items),
                "val_loss_mean": statistics.fmean(losses),
                "val_loss_std": statistics.stdev(losses) if len(losses) > 1 else 0.0,
                "bpb_mean": statistics.fmean(bpbs),
                "bpb_std": statistics.stdev(bpbs) if len(bpbs) > 1 else 0.0,
                "seconds_mean": statistics.fmean(seconds),
            }
        )
    rows.sort(key=lambda row: (row["seq"], VARIANTS.index(row["variant"])))
    return rows


def print_table(rows: list[dict]) -> None:
    print(
        "| seq | varyant | params | FLOP/adim | adim | val loss | BPB | sure (s) |",
        flush=True,
    )
    print("|---:|---|---:|---:|---:|---:|---:|---:|", flush=True)
    for row in rows:
        print(
            f"| {row['seq']} | {row['variant']} | {row['params']:,} | "
            f"{row['flops_per_step']:.3e} | {row['steps']} | "
            f"{row['val_loss_mean']:.4f} +- {row['val_loss_std']:.4f} | "
            f"{row['bpb_mean']:.4f} +- {row['bpb_std']:.4f} | "
            f"{row['seconds_mean']:.1f} |",
            flush=True,
        )


# --- Ana akis -------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Yinelemeli alternatif pilotu (CPU, esit butce)"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--shards", type=int, default=2, help="egitim icin ilk N shard")
    parser.add_argument("--val-tokens", type=int, default=4096,
                        help="her shard'in sonundan dogrulamaya ayrilan token")
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--seqs", type=int, nargs="+", default=[128, 512])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=300, help="seq 128 icin adim")
    parser.add_argument("--steps-medium", type=int, default=75,
                        help="seq > 128 icin adim (ayni token butcesi: 75*512 = 300*128)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--window", type=int, default=64,
                        help="rglru_window varyantinin yerel pencere boyu")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS),
                        choices=list(VARIANTS))
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    max_seq = max(args.seqs)
    vocab = Vocab.load(VOCAB_PATH)
    bytes_lut = byte_lookup(vocab, VOCAB_SIZE)
    paths = pick_shard_paths(args.data_dir, args.shards)
    fingerprint = fingerprint_of_vocab(VOCAB_PATH)
    shards = [load_shard(path, expected_fingerprint=fingerprint) for path in paths]
    train_shards, val_shards = split_train_validation(shards, args.val_tokens, max_seq)

    print(
        f"veri: {len(paths)} shard ({args.data_dir}), batch={args.batch} "
        f"val_batches={args.val_batches} seqs={args.seqs} seeds={args.seeds}",
        flush=True,
    )
    runs: list[dict] = []
    for seq_len in args.seqs:
        steps = args.steps if seq_len <= 128 else args.steps_medium
        base = dense_base(seq_len)
        target = base.parameter_count
        dense_cfg = match_dense_budget(base, target)
        rec_cfgs = {
            name: match_recurrent_budget(name, target, window=args.window)
            for name in args.variants
            if name != "dense"
        }
        print(
            f"seq {seq_len}: adim {steps}, hedef parametre {target:,}; "
            + ", ".join(
                f"{name} d={cfg.d_model} f={cfg.ffn_dim} "
                f"({cfg.parameter_count:,})"
                for name, cfg in rec_cfgs.items()
            ),
            flush=True,
        )
        for name in args.variants:
            for seed in args.seeds:
                run = run_variant(
                    name, dense_cfg, rec_cfgs.get(name), args,
                    train_shards, val_shards, bytes_lut, seq_len, steps, seed,
                )
                runs.append(run)
                print(
                    f"  {name} seed={seed}: val loss {run['val_loss']:.4f} "
                    f"BPB {run['bpb']:.4f} ({run['seconds']:.1f}s)",
                    flush=True,
                )
    rows = summarize(runs)
    print_table(rows)
    if args.json_out:
        args.json_out.write_text(
            json.dumps(
                {
                    "settings": {k: (str(v) if isinstance(v, Path) else v)
                                 for k, v in vars(args).items()},
                    "runs": runs,
                    "summary": rows,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    print("RECURRENT_PILOT_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
