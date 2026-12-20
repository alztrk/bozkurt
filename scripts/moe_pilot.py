"""MoE FFN pilotu: dense SwiGLU'ya karsi Top-1/Top-2 yonlendirme (CPU, kisa egitim).

Amac: mevcut CausalTransformer'da FFN'i izole olarak MoEFFN ile degistirip ayni
veri, ayni token butcesi ve ayni seed ile karsilastirmak. Iki ayri bütce ekseni:
- ``equal_active``: token basina aktif FFN parametresi dense ile ayni
  (expert_ffn_dim = dense_ffn_dim / top_k).
- ``equal_total``: toplam FFN parametresi dense ile ayni
  (expert_ffn_dim = dense_ffn_dim / n_experts).
Router parametresi (~d_model*n_experts/katman) iki bütcede de kucuk bir fazlaliktir;
tam sayi yuvarlamasini tablolardaki gercek parametre sayilari gosterir.

Kullanim:
  python scripts/moe_pilot.py
  python scripts/moe_pilot.py --steps 300 --seeds 17 23 29
  python scripts/moe_pilot.py --json-out moe_pilot.json

Olcumler: val loss (nat/token), BPB (metin tokenlarinda nat/bayt/ln2; bayt
tablosu sozlukten gercek UTF-8 cozumlemesiyle), toplam/aktif parametre,
FLOP/adim tahmini (6*N_aktif*T + 12*d_model*sum pairs; arch_pilot ile ayni
yaklasim), egitim suresi ve dogrulama kumesi uzerindeki uzman yuku.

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
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.config import ModelConfig  # noqa: E402
from bozkurt.dataset import TokenBatcher, Vocab, fingerprint_of_vocab, load_shard  # noqa: E402
from bozkurt.dataset.btid import TokenShard  # noqa: E402
from bozkurt.dataset.vocab import BOS_ID, EOS_ID, PAD_ID, UNK_ID  # noqa: E402
from bozkurt.model.moe import MoEFFN  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402

VOCAB_PATH = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"
DEFAULT_DATA_DIR = ROOT / "data" / "tokenized_v7" / "en" / "general"

# Istenen karsilastirma: dense taban, top-1 (2/4 uzman), top-2 (2/4 uzman).
MOE_VARIANTS: dict[str, tuple[int, int]] = {
    "top1_e2": (2, 1),
    "top1_e4": (4, 1),
    "top2_e2": (2, 2),
    "top2_e4": (4, 2),
}
DESIGNS = ("equal_active", "equal_total")


@dataclass(frozen=True)
class MoESpec:
    n_experts: int
    top_k: int
    expert_ffn_dim: int


# --- Model ----------------------------------------------------------------------

def base_config(seq_len: int) -> ModelConfig:
    """d_model 128, 4 katman, 2 baslik (head_dim 64), ffn 352 (~2,9M parametre)."""
    return ModelConfig(
        d_model=128,
        n_layers=4,
        n_heads=2,
        ffn_dim=352,
        max_seq_len=seq_len,
    )


def build_model(cfg: ModelConfig, spec: MoESpec | None) -> CausalTransformer:
    """Dense model kur; spec varsa her blokta FFN'i MoEFFN ile degistir."""
    model = CausalTransformer(cfg)
    if spec is None:
        return model
    for block in model.blocks:
        block.feed_forward = MoEFFN(
            cfg,
            n_experts=spec.n_experts,
            top_k=spec.top_k,
            expert_ffn_dim=spec.expert_ffn_dim,
        )
    # CausalTransformer'in artik izdusum baslatmasi MoE'yi tanimaz; ayni
    # GPT-2 tarzi olcek burada MoE uzmanlarina uygulanir (diger agirliklar 0.02).
    residual_std = 0.02 / math.sqrt(2 * cfg.effective_n_layers)
    for block in model.blocks:
        moe = block.feed_forward
        assert isinstance(moe, MoEFFN)
        for expert in list(moe.experts) + list(moe.shared_experts):
            for linear in expert.modules():
                if isinstance(linear, nn.Linear):
                    nn.init.normal_(linear.weight, mean=0.0, std=0.02)
            nn.init.normal_(expert.down_proj.weight, mean=0.0, std=residual_std)
        nn.init.normal_(moe.router.weight, mean=0.0, std=0.02)
    return model


def parameter_counts(model: CausalTransformer) -> tuple[int, int]:
    """(toplam, aktif) parametre; aktif = toplam - calismayan uzmanlar."""
    total = sum(parameter.numel() for parameter in model.parameters())
    inactive = sum(
        (module.n_experts - module.top_k) * module.expert_parameter_count
        for module in model.modules()
        if isinstance(module, MoEFFN)
    )
    return total, total - inactive


def causal_pairs(seq_len: int) -> int:
    return seq_len * (seq_len + 1) // 2


def estimate_flops_per_step(
    active_params: int, cfg: ModelConfig, seq_len: int, batch: int
) -> float:
    """6*N_aktif*T (ileri+geri) + dikkat skor matrisleri (arch_pilot ile ayni)."""
    tokens = seq_len * batch
    flops = 6.0 * active_params * tokens
    attention = 12.0 * causal_pairs(seq_len) * cfg.d_model * cfg.n_layers
    return flops + attention


# --- Veri -----------------------------------------------------------------------

def pick_shard_paths(data_dir: Path, count: int) -> list[Path]:
    paths = sorted(data_dir.rglob("*.btok"))
    if len(paths) < count:
        raise ValueError(f"{data_dir} altinda {count} shard yok (bulunan {len(paths)})")
    return paths[:count]


def split_train_validation(
    shards: list[TokenShard], val_tokens: int, seq_len: int
) -> tuple[list[TokenShard], list[TokenShard]]:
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
    """Token basina metin bayti; ozel belirtecler BPB'den haric."""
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


def moe_modules(model: CausalTransformer) -> list[MoEFFN]:
    return [m for m in model.modules() if isinstance(m, MoEFFN)]


def batch_loss(
    model: CausalTransformer, inputs: torch.Tensor, targets: torch.Tensor,
    aux_coef: float,
) -> torch.Tensor:
    logits = model(inputs)
    loss = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1)
    )
    modules = moe_modules(model)
    if modules:
        # Switch tarzi yuk dengeleme: katman basina katsayi (toplam aux ~ katman sayisi).
        aux = torch.stack([module.last_aux_loss for module in modules]).sum()
        loss = loss + aux_coef * aux
    return loss


def evaluate(
    model: CausalTransformer,
    val_shards: list[TokenShard],
    seq_len: int,
    batch: int,
    val_batches: int,
    seed: int,
    bytes_lut: np.ndarray,
) -> tuple[float, float, np.ndarray | None]:
    """(val loss, BPB, uzman atama sayilari [katman, uzman] ya da None)."""
    model.eval()
    batcher = TokenBatcher(val_shards, seq_len, batch, mode="stream", seed=seed)
    modules = moe_modules(model)
    counts = (
        np.zeros((len(modules), modules[0].n_experts), dtype=np.int64)
        if modules else None
    )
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
            if counts is not None:
                for index, module in enumerate(modules):
                    counts[index] += module.last_expert_counts.numpy()
            total_nats += float(ce.sum())
            total_tokens += targets.numel()
            byte_counts = bytes_lut[targets.numpy()]
            text_mask = byte_counts > 0
            text_nats += float(ce.view(targets.shape)[text_mask].sum())
            text_bytes += int(byte_counts[text_mask].sum())
    model.train()
    val_loss = total_nats / max(total_tokens, 1)
    bpb = text_nats / max(text_bytes, 1) / math.log(2.0)
    return val_loss, bpb, counts


def run_variant(
    name: str,
    spec: MoESpec | None,
    cfg: ModelConfig,
    args: argparse.Namespace,
    seed: int,
    train_shards: list[TokenShard],
    val_shards: list[TokenShard],
    bytes_lut: np.ndarray,
) -> dict:
    torch.manual_seed(seed)
    model = build_model(cfg, spec)
    total_params, active_params = parameter_counts(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    batcher = TokenBatcher(train_shards, args.seq, args.batch, mode="stream", seed=seed)
    warmup = max(1, int(args.steps * args.warmup_frac))
    flops_step = estimate_flops_per_step(active_params, cfg, args.seq, args.batch)
    started = time.perf_counter()
    losses: list[float] = []
    model.train()
    for step in range(args.steps):
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args.steps, args.lr, warmup)
        inputs, targets = batcher.next_batch()
        loss = batch_loss(model, inputs, targets, args.aux_coef)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    train_seconds = time.perf_counter() - started
    val_loss, bpb, counts = evaluate(
        model, val_shards, args.seq, args.batch, args.val_batches,
        seed + args.seq, bytes_lut,
    )
    return {
        "variant": name,
        "seed": seed,
        "total_params": total_params,
        "active_params": active_params,
        "flops_per_step": flops_step,
        "steps": args.steps,
        "tokens": args.steps * args.seq * args.batch,
        "train_loss": round(float(np.mean(losses[-5:])), 4),
        "val_loss": val_loss,
        "bpb": bpb,
        "seconds": train_seconds,
        "expert_ffn_dim": spec.expert_ffn_dim if spec else cfg.ffn_dim,
        "n_experts": spec.n_experts if spec else 1,
        "top_k": spec.top_k if spec else 0,
        "expert_counts": counts.tolist() if counts is not None else None,
    }


# --- Ozet / tablo ---------------------------------------------------------------

def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else 0.0


def summarize(rows: list[dict]) -> dict:
    """Ayni varyantin seed kosularini ortalama +/- standart sapmaya indirger."""
    loss_mean, loss_std = mean_std([row["val_loss"] for row in rows])
    bpb_mean, bpb_std = mean_std([row["bpb"] for row in rows])
    counts = None
    if rows[0]["expert_counts"] is not None:
        counts = np.mean([np.asarray(row["expert_counts"]) for row in rows], axis=0)
    return {
        "variant": rows[0]["variant"],
        "seeds": len(rows),
        "total_params": rows[0]["total_params"],
        "active_params": rows[0]["active_params"],
        "flops_per_step": rows[0]["flops_per_step"],
        "val_loss_mean": loss_mean,
        "val_loss_std": loss_std,
        "bpb_mean": bpb_mean,
        "bpb_std": bpb_std,
        "seconds_mean": float(np.mean([row["seconds"] for row in rows])),
        "expert_counts": counts,
    }


def routing_line(summary: dict) -> str:
    if summary["expert_counts"] is None:
        return "| - | - | - |"
    # Katmanlar toplanir: genel uzman yuku (atama orani, %).
    counts = np.asarray(summary["expert_counts"]).sum(axis=0)
    fractions = counts / counts.sum()
    ideal = 100.0 / len(fractions)
    ratio = float(fractions.max() / max(fractions.min(), 1e-12))
    spread = " ".join(f"{100 * value:.1f}" for value in fractions)
    return f"| {spread} | {ideal:.1f} | {ratio:.2f} |"


def print_design_table(design: str, summaries: list[dict]) -> None:
    print(f"\n### {design}", flush=True)
    print(
        "| model | toplam par. | aktif par. | FLOP/adim | val loss | BPB | sure (s, ort.) |",
        flush=True,
    )
    print("|---|---:|---:|---:|---:|---:|---:|", flush=True)
    for summary in summaries:
        print(
            f"| {summary['variant']} | {summary['total_params']:,} | "
            f"{summary['active_params']:,} | {summary['flops_per_step']:.3e} | "
            f"{summary['val_loss_mean']:.4f} +/- {summary['val_loss_std']:.4f} | "
            f"{summary['bpb_mean']:.4f} +/- {summary['bpb_std']:.4f} | "
            f"{summary['seconds_mean']:.1f} |",
            flush=True,
        )
    print("\n| model | uzman yuku (%) | ideal (%) | max/min |", flush=True)
    print("|---|---|---:|---:|", flush=True)
    for summary in summaries:
        print(f"| {summary['variant']} {routing_line(summary)}", flush=True)


# --- Ana akis -------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MoE FFN pilotu (CPU, kisa egitim)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--val-tokens", type=int, default=4096)
    parser.add_argument("--val-batches", type=int, default=8)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=300, help="varyant basina adim")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-frac", type=float, default=0.1)
    parser.add_argument("--aux-coef", type=float, default=0.01,
                        help="yuk dengeleme kaybi katsayisi (katman basina)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    base = base_config(args.seq)

    vocab = Vocab.load(VOCAB_PATH)
    bytes_lut = byte_lookup(vocab, base.vocab_size)
    paths = pick_shard_paths(args.data_dir, args.shards)
    fingerprint = fingerprint_of_vocab(VOCAB_PATH)
    shards = [load_shard(path, expected_fingerprint=fingerprint) for path in paths]
    train_shards, val_shards = split_train_validation(shards, args.val_tokens, args.seq)

    print(
        f"veri: {len(paths)} shard ({args.data_dir}), seq={args.seq} batch={args.batch} "
        f"adim={args.steps} seeds={args.seeds} aux_coef={args.aux_coef}",
        flush=True,
    )

    raw: dict[str, list[dict]] = {}
    for seed in args.seeds:
        dense = run_variant(
            "dense", None, base, args, seed, train_shards, val_shards, bytes_lut
        )
        raw.setdefault("dense", []).append(dense)
        print(
            f"seed {seed}: dense val {dense['val_loss']:.4f} bpb {dense['bpb']:.4f} "
            f"({dense['seconds']:.1f}s)",
            flush=True,
        )
        for design in DESIGNS:
            for name, (n_experts, top_k) in MOE_VARIANTS.items():
                expert_dim = (
                    base.ffn_dim // top_k
                    if design == "equal_active"
                    else base.ffn_dim // n_experts
                )
                spec = MoESpec(n_experts, top_k, expert_dim)
                row = run_variant(
                    name, spec, base, args, seed, train_shards, val_shards, bytes_lut
                )
                row["design"] = design
                raw.setdefault(f"{design}:{name}", []).append(row)
                print(
                    f"seed {seed}: {design}:{name} (E={n_experts} K={top_k} "
                    f"ffn={expert_dim}) val {row['val_loss']:.4f} "
                    f"bpb {row['bpb']:.4f} ({row['seconds']:.1f}s)",
                    flush=True,
                )

    print_design_table("equal_active", [summarize(raw["dense"])] + [
        summarize(raw[f"equal_active:{name}"]) for name in MOE_VARIANTS
    ])
    print_design_table("equal_total", [summarize(raw["dense"])] + [
        summarize(raw[f"equal_total:{name}"]) for name in MOE_VARIANTS
    ])

    if args.json_out:
        payload = {
            "settings": vars(args) | {"data_dir": str(args.data_dir)},
            "runs": {key: rows for key, rows in raw.items()},
            "summary": {
                key: summarize(rows) for key, rows in raw.items()
            },
        }
        args.json_out.write_text(
            json.dumps(payload, indent=1, default=str), encoding="utf-8"
        )
    print("MOE_PILOT_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
