"""Mimari pilot harness'i: esit token (ve istenirse esit FLOP) butcesinde CPU kisa egitim.

Amac: GQA, latent KV (MLA-benzeri), pencere+hibrit, looped depth ve MTP gibi
mimari seceneklerini ayni veri, ayni token butcesi ve ayni seed ile karsilastirmak.
Bu bir *mekanik* pilottur: kucuk model, az adim, tek seed. Sonuclar yon bilgisidir;
buyuk olcek kalitesinin kaniti degildir (bkz. docs/arch-pilots.md).

Kullanim:
  python scripts/arch_pilot.py                       # 6 varyant, varsayilan butce
  python scripts/arch_pilot.py --steps 20 --variants dense gqa loop2
  python scripts/arch_pilot.py --match-params        # d_model/ffn_dim ile esit parametre
  python scripts/arch_pilot.py --equal-flop          # adimlari FLOP butcesine gore olcekle
  python scripts/arch_pilot.py --json-out pilot.json

Veri: data/tokenized_v7 altindan sinirli sayida BTID shard (varsayilan 2).
Her shard'in son --val-tokens tokeni dogrulamaya ayrilir; egitim kalan kisimda.
Sozluk: data/v6_tokenizer/final_bpe_16k.vocab (v7 shard'larinin parmak iziyle
eslesir; BPB bayt tablosu ve parmak izi dogrulamasi bu dosyadan).

Olcumler:
- params: ModelConfig.parameter_count (analitik; gercek modelle dogrulanir)
- FLOP/adim: F = 6*N*T + 6*N_trunk*T*(loop_count-1) + 12*d_model*loop_count*sum_l pairs_l
  * 6*N*T: agirlik matmulleri (ileri 2NT, geri ~2x ileri), T = seq*batch token/adim
  * ikinci terim: looped govde ayni bloklari tekrar calistirir (gomme/head bir kez)
  * pairs_l: nedensel maskede izin verilen (q,k) cifti; pencere varsa kirpilir
    (QK^T + AV skor matrisleri; ileri 4*pairs*d_model, egitimde ~3x)
- val loss: dogrulama tokenlarinda ortalama nat (yalnizca ana LM basligi; MTP
  yardimci kaybi egitimde kullanilir ama olcumde ana baslik esas alinir)
- bpb: metin tokenlarinda toplam nat / toplam bayt / ln2 (ozel belirtecler haric)

GPU kullanilmaz: cihaz her zaman CPU'dur; torch.cuda'ya dokunulmaz.
"""

import argparse
import json
import math
import sys
import time
from dataclasses import replace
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
from bozkurt.model.transformer import CausalTransformer  # noqa: E402

VOCAB_PATH = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"
DEFAULT_DATA_DIR = ROOT / "data" / "tokenized_v7" / "en" / "general"


# --- Konfigurasyon varyantlari -------------------------------------------------

def base_config(seq_len: int) -> ModelConfig:
    """d_model 128, 4 katman, 2 baslik (head_dim 64), ffn 352 (~2,9M parametre)."""
    return ModelConfig(
        d_model=128,
        n_layers=4,
        n_heads=2,
        ffn_dim=352,
        max_seq_len=seq_len,
    )


def default_variants(base: ModelConfig) -> dict[str, ModelConfig]:
    """Tek degisken ilkesi: her varyant tabandan yalnizca bir eksende ayrilir."""
    return {
        "dense": base,
        "gqa": replace(base, n_kv_heads=max(1, base.n_heads // 2)),
        "latent_kv": replace(base, latent_kv_dim=32, latent_rope_dim=16),
        "window_hybrid": replace(
            base,
            attention_window_size=64,
            global_layer_interval=2,
            window_backend="mask",
        ),
        "loop2": replace(base, loop_count=2),
        "mtp2": replace(base, mtp_depth=2),
    }


def match_parameter_budget(cfg: ModelConfig, target: int) -> ModelConfig:
    """d_model (head_dim 64 sabit) ve ffn oranini tarayarak hedefe en yakin konfigurasyon.

    Yalnizca yeni ModelConfig uretir; varyantin diger bayraklari korunur.
    n_kv_heads, n_heads'i bolmelidir; uymayan adaylar atlanir.
    """
    best, best_err = cfg, abs(cfg.parameter_count - target)
    for d_model in (64, 128, 192, 256, 320, 384):
        n_heads = d_model // 64
        if cfg.n_kv_heads is not None and n_heads % cfg.n_kv_heads != 0:
            continue
        if cfg.n_kv_heads_global is not None and n_heads % cfg.n_kv_heads_global != 0:
            continue
        if cfg.gated_attention:
            continue
        for ratio in (2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5):
            ffn_dim = int(d_model * ratio)
            candidate = replace(cfg, d_model=d_model, n_heads=n_heads, ffn_dim=ffn_dim)
            err = abs(candidate.parameter_count - target)
            if err < best_err:
                best, best_err = candidate, err
    return best


# --- FLOP tahmini ---------------------------------------------------------------

def causal_pairs(seq_len: int, window: int | None) -> int:
    """Nedensel maskede izin verilen (q, k) cifti sayisi."""
    if window is None or window >= seq_len:
        return seq_len * (seq_len + 1) // 2
    return window * (window + 1) // 2 + (seq_len - window) * window


def estimate_flops_per_step(cfg: ModelConfig, seq_len: int, batch: int) -> float:
    """Bir egitim adiminin yaklasik FLOP'u (formul modul docstring'inde)."""
    tokens = seq_len * batch
    flops = 6.0 * cfg.parameter_count * tokens
    trunk = cfg.parameter_count - cfg.vocab_size * cfg.d_model - cfg.d_model
    flops += 6.0 * trunk * tokens * (cfg.loop_count - 1)
    attn = 0.0
    for layer in range(cfg.n_layers):
        pairs = causal_pairs(seq_len, cfg.layer_window_size(layer))
        attn += 12.0 * pairs * cfg.d_model
    return flops + attn * cfg.loop_count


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


def batch_loss(
    model: CausalTransformer,
    mtp_weight: float,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Ana LM kaybi (+ MTP yardimci kaybi, train.py ile ayni kaydirma kurali)."""
    if model.config.mtp_depth > 0:
        logits, futures = model.forward_with_mtp(inputs)
    else:
        logits, futures = model(inputs), ()
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))
    aux_terms = []
    for head_index, future in enumerate(futures):
        shift = head_index + 1
        if future.shape[1] > shift:
            aux_terms.append(
                F.cross_entropy(
                    future[:, :-shift].float().reshape(-1, future.shape[-1]),
                    targets[:, shift:].reshape(-1),
                )
            )
    if aux_terms:
        loss = loss + mtp_weight * torch.stack(aux_terms).mean()
    return loss


def evaluate(
    model: CausalTransformer,
    val_shards: list[TokenShard],
    seq_len: int,
    batch: int,
    val_batches: int,
    seed: int,
    bytes_lut: np.ndarray,
) -> tuple[float, float]:
    """(val loss nat/token, BPB). Ayni seed her varyantta ayni pencereleri verir."""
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
    cfg: ModelConfig,
    args: argparse.Namespace,
    train_shards: list[TokenShard],
    val_shards: list[TokenShard],
    bytes_lut: np.ndarray,
    steps: int,
) -> dict:
    torch.manual_seed(args.seed)
    model = CausalTransformer(cfg)
    actual_params = model.parameter_count()
    if actual_params != cfg.parameter_count:
        raise RuntimeError(
            f"parametre uyusmazligi ({name}): analitik {cfg.parameter_count}, "
            f"gercek {actual_params}"
        )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    batcher = TokenBatcher(
        train_shards, args.seq, args.batch, mode="stream", seed=args.seed
    )
    warmup = max(1, int(steps * args.warmup_frac))
    flops_step = estimate_flops_per_step(cfg, args.seq, args.batch)
    started = time.perf_counter()
    losses: list[float] = []
    model.train()
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, steps, args.lr, warmup)
        inputs, targets = batcher.next_batch()
        loss = batch_loss(model, args.mtp_weight, inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    train_seconds = time.perf_counter() - started
    val_loss, bpb = evaluate(
        model, val_shards, args.seq, args.batch, args.val_batches,
        args.seed + args.seq, bytes_lut,
    )
    return {
        "variant": name,
        "steps": steps,
        "tokens": steps * args.seq * args.batch,
        "params": cfg.parameter_count,
        "flops_per_step": flops_step,
        "total_flops": flops_step * steps,
        "train_loss": round(float(np.mean(losses[-5:])), 4),
        "val_loss": round(val_loss, 4),
        "bpb": round(bpb, 4),
        "seconds": round(train_seconds, 1),
        "d_model": cfg.d_model,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.effective_n_kv_heads,
        "ffn_dim": cfg.ffn_dim,
        "loop_count": cfg.loop_count,
        "mtp_depth": cfg.mtp_depth,
        "window": cfg.attention_window_size,
        "global_interval": cfg.global_layer_interval,
        "latent_kv_dim": cfg.latent_kv_dim,
    }


# --- Ana akis -------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU mimari pilotlari (esit butce)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--shards", type=int, default=2, help="egitim icin ilk N shard")
    parser.add_argument("--val-tokens", type=int, default=4096,
                        help="her shard'in sonundan dogrulamaya ayrilan token")
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=40, help="varyant basina adim")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.1)
    parser.add_argument("--mtp-weight", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=1,
                        help="varyanti N kez kos; kayiplar ayni kalmali, en kisa sure raporlanir")
    parser.add_argument("--variants", nargs="+", default=None,
                        help="dense gqa latent_kv window_hybrid loop2 mtp2")
    parser.add_argument("--match-params", action="store_true",
                        help="d_model/ffn_dim ile taban parametre sayisina yaklastir")
    parser.add_argument("--equal-flop", action="store_true",
                        help="adimlari taban FLOP/param oranina gore olcekle")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    base = base_config(args.seq)
    variants = default_variants(base)
    if args.variants:
        unknown = [name for name in args.variants if name not in variants]
        if unknown:
            raise SystemExit(f"bilinmeyen varyant: {unknown} (secenekler: {', '.join(variants)})")
        variants = {name: variants[name] for name in args.variants}
    if args.match_params:
        target = base.parameter_count
        variants = {name: match_parameter_budget(cfg, target) for name, cfg in variants.items()}

    vocab = Vocab.load(VOCAB_PATH)
    bytes_lut = byte_lookup(vocab, base.vocab_size)
    paths = pick_shard_paths(args.data_dir, args.shards)
    fingerprint = fingerprint_of_vocab(VOCAB_PATH)
    shards = [load_shard(path, expected_fingerprint=fingerprint) for path in paths]
    train_shards, val_shards = split_train_validation(shards, args.val_tokens, args.seq)

    dense_flops = estimate_flops_per_step(base, args.seq, args.batch)
    print(
        f"veri: {len(paths)} shard ({args.data_dir}), seq={args.seq} batch={args.batch} "
        f"val_batches={args.val_batches} seed={args.seed}",
        flush=True,
    )
    print(
        "| varyant | params | FLOP/adim | adim | val loss | bpb | sure (s) |",
        flush=True,
    )
    print("|---|---:|---:|---:|---:|---:|---:|", flush=True)
    results: list[dict] = []
    for name, cfg in variants.items():
        steps = args.steps
        if args.equal_flop:
            flops = estimate_flops_per_step(cfg, args.seq, args.batch)
            steps = max(1, round(args.steps * dense_flops / flops))
        runs = [
            run_variant(name, cfg, args, train_shards, val_shards, bytes_lut, steps)
            for _ in range(max(1, args.repeat))
        ]
        # Determinik kosular ayni kaybi vermeli; sure CPU cekismesinden etkilenir,
        # bu yuzden en kisa kosu raporlanir.
        if any(abs(run["val_loss"] - runs[0]["val_loss"]) > 1e-9 for run in runs[1:]):
            print(f"uyari: {name} tekrarlari arasinda kayip farki var (determinizm?)",
                  flush=True)
        row = min(runs, key=lambda run: run["seconds"])
        row["repeat"] = len(runs)
        results.append(row)
        print(
            f"| {name} | {row['params']:,} | {row['flops_per_step']:.3e} | "
            f"{row['steps']} | {row['val_loss']:.4f} | {row['bpb']:.4f} | "
            f"{row['seconds']:.1f} |",
            flush=True,
        )
    if args.json_out:
        args.json_out.write_text(
            json.dumps({"settings": vars(args) | {"data_dir": str(args.data_dir)},
                        "results": results}, indent=1, default=str),
            encoding="utf-8",
        )
    print("ARCH_PILOT_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
