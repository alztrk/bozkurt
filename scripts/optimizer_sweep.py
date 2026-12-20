"""Optimizer LR taramasi (Asama 1): AdamW, Muon, NorMuon, SCALE.

Ayni model/veri/token butcesi/seed ile her optimizer icin BAGIMSIZ LR
taramasi yapar. Metrikler: val loss, TR/EN gercek UTF-8 BPB, tok/s,
optimizer adim suresi, fwd/bwd suresi, gradyan normu, loss spike/NaN sayisi,
CPU RSS.

Protokol:
- Butun kosular ayni baslangic agirliklari (seed), ayni veri sirasi ve ayni
  token butcesini (steps x batch x seq) kullanir.
- AdamW/SCALE: tek LR knobu butun parametre gruplarina uygulanir.
- Muon/NorMuon: taranan LR Muon matris grubunundur; gomme ve 1B gruplar
  train.py varsayilanindaki AdamW LR'inda (--adam-lr, 3e-4) sabittir.
- LR programi: kisa warmup + cosine (min oran 0.1); butun gruplar ayni
  carpanla olceklenir (train.py:844-847 davranisi).

CPU ilk eleme:
  .venv\\Scripts\\python.exe scripts\\optimizer_sweep.py --device cpu --steps 500

GPU plani (kod yolu hazir; bu makinede kosulmadi):
  .venv\\Scripts\\python.exe scripts\\optimizer_sweep.py --device cuda --steps 1000 --dtype bf16
"""

import argparse
import contextlib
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
from bozkurt.optimizer import HybridMuonAdamW, SCALE  # noqa: E402

# Her optimizer kendi dogal LR olceginde taranir (en az 4 nokta, log aralik).
DEFAULT_LR_GRIDS: dict[str, tuple[float, ...]] = {
    "adamw": (1e-4, 3e-4, 1e-3, 3e-3, 1e-2),
    "muon": (5e-3, 1e-2, 2e-2, 5e-2),
    "normuon": (5e-3, 1e-2, 2e-2, 5e-2),
    "scale": (3e-4, 1e-3, 3e-3, 1e-2),
}
OPTIMIZER_NAMES = tuple(DEFAULT_LR_GRIDS)


# --- Ortam ----------------------------------------------------------------------

def configure_threads(threads: int, device: str) -> None:
    """CPU'da en fazla `threads` torch thread'i; GPU kosusunda dokunma."""
    if device != "cpu":
        return
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # is parcacigi havuzu zaten baslatildiysa


def set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def rss_mb() -> tuple[float | None, float | None]:
    """(anlik, tepe) calisma kumesi MB. Windows'ta psapi, Unix'te resource.

    Tepe deger surec omrunun zirvesidir (kosular arasi sifirlanamaz).
    """
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None, None
        mib = 1024.0 * 1024.0
        return counters.WorkingSetSize / mib, counters.PeakWorkingSetSize / mib
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return peak, peak


# --- Veri -----------------------------------------------------------------------

@dataclass
class SweepData:
    vocab: Vocab
    bytes_lut: np.ndarray
    train_shards: list[TokenShard]
    val_shards: dict[str, list[TokenShard]]

    @property
    def total_train_tokens(self) -> int:
        return sum(len(s) for s in self.train_shards)


def byte_lookup(vocab: Vocab) -> np.ndarray:
    """Token -> gercek UTF-8 bayt sayisi (BPB paydasi)."""
    table = np.zeros(vocab.total_size, dtype=np.int64)
    for token_id in range(vocab.total_size):
        table[token_id] = len(vocab.decode_bytes([token_id]))
    table[BOS_ID] = 0
    table[PAD_ID] = 0
    table[EOS_ID] = 0
    table[UNK_ID] = 1
    return table


def load_data(args: argparse.Namespace) -> SweepData:
    vocab = Vocab.load(args.vocab)
    fingerprint = fingerprint_of_vocab(args.vocab)
    train_shards: list[TokenShard] = []
    val_shards: dict[str, list[TokenShard]] = {"tr": [], "en": []}
    for domain in args.domains:
        paths = sorted((Path(args.data_root) / domain).glob("*.btok"))
        paths = paths[: args.shards_per_domain]
        if len(paths) < args.shards_per_domain:
            raise SystemExit(f"{domain}: {args.shards_per_domain} shard yok")
        for path in paths:
            shard = load_shard(path, expected_fingerprint=fingerprint)
            language = "tr" if ("\\tr\\" in str(path) or "/tr/" in str(path)) else "en"
            take = min(args.val_tokens, max(0, len(shard) // 4))
            if take < args.seq + 1:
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
    if not train_shards or not val_shards["tr"] or not val_shards["en"]:
        raise SystemExit("egitim/dogrulama shard'lari eksik")
    return SweepData(
        vocab=vocab,
        bytes_lut=byte_lookup(vocab),
        train_shards=train_shards,
        val_shards=val_shards,
    )


# --- Model ve optimizer ---------------------------------------------------------

def make_config(args: argparse.Namespace, vocab_size: int) -> ModelConfig:
    return ModelConfig(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_dim=args.ffn_dim,
        vocab_size=vocab_size,
        max_seq_len=args.seq,
    )


def split_groups(model: CausalTransformer):
    """(matris, gomme, 1B) gruplari: train.py:445-454 ile ayni ayrim."""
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


def build_optimizer(name: str, model: CausalTransformer, lr: float,
                    args: argparse.Namespace, device: torch.device):
    """(optimizer, grup basina taban LR listesi)."""
    matrix, embed, nowd = split_groups(model)
    wd = args.weight_decay
    if name == "adamw":
        groups = [
            {"params": matrix, "weight_decay": wd},
            {"params": embed, "weight_decay": wd},
            {"params": nowd, "weight_decay": 0.0},
        ]
        opt = torch.optim.AdamW(
            groups, lr=lr, betas=args.betas,
            weight_decay=wd, fused=(device.type == "cuda"),
        )
        base = [lr] * len(opt.param_groups)
    elif name in ("muon", "normuon"):
        groups = [
            {"params": matrix, "use_muon": True, "lr": lr},
            {"params": embed, "use_muon": False, "lr": args.adam_lr},
            {"params": nowd, "use_muon": False, "lr": args.adam_lr,
             "weight_decay": 0.0},
        ]
        opt = HybridMuonAdamW(
            groups, lr=args.adam_lr, betas=args.betas, weight_decay=wd,
            momentum=args.muon_momentum, row_norm=(name == "normuon"),
            ns_steps=args.ns_steps,
        )
        base = [lr, args.adam_lr, args.adam_lr]
    elif name == "scale":
        # Resmi gruplama: gizli katmanlar + gomme "main" (gomme col_dim=0),
        # bagimsiz cikti basligi varsa "secondary" (son-katman momentumu),
        # 1B norm/skaler "oned" (AdamW).
        groups = [
            {"params": matrix, "role": "main", "col_dim": 1},
            {"params": embed, "role": "main", "col_dim": 0},
            {"params": nowd, "role": "oned", "weight_decay": 0.0},
        ]
        opt = SCALE(
            groups, lr=lr, momentum=args.scale_momentum,
            betas=args.betas, weight_decay=wd,
        )
        base = [lr] * len(opt.param_groups)
    else:
        raise ValueError(f"bilinmeyen optimizer: {name}")
    for group, value in zip(opt.param_groups, base):
        group["_base_lr"] = float(value)
    return opt


def lr_multiplier(step: int, steps: int, warmup: int, min_ratio: float) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def make_autocast(device: torch.device, dtype_name: str):
    if device.type != "cuda":
        return contextlib.nullcontext
    dtype = torch.float16 if dtype_name == "float16" else torch.bfloat16
    return lambda: torch.autocast("cuda", dtype=dtype)


# --- Degerlendirme --------------------------------------------------------------

@torch.no_grad()
def evaluate(model: CausalTransformer, shards: list[TokenShard], args,
             seed: int, bytes_lut: np.ndarray, device: torch.device,
             autocast_ctx) -> dict:
    """(loss, gercek UTF-8 BPB, token) tek dil/karisim uzerinde."""
    model.eval()
    batcher = TokenBatcher(shards, args.seq, args.batch, mode="stream", seed=seed)
    total_nats = 0.0
    total_tokens = 0
    text_nats = 0.0
    text_bytes = 0
    for _ in range(args.val_batches):
        inputs, targets = batcher.next_batch()
        inputs = inputs.to(device)
        targets = targets.to(device)
        with autocast_ctx():
            logits = model(inputs)
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
            reduction="none",
        )
        total_nats += float(ce.sum())
        total_tokens += targets.numel()
        byte_counts = bytes_lut[targets.cpu().numpy()]
        mask = byte_counts > 0
        text_nats += float(ce.view(targets.shape)[torch.from_numpy(mask).to(device)].sum())
        text_bytes += int(byte_counts[mask].sum())
    model.train()
    return {
        "loss": total_nats / max(total_tokens, 1),
        "bpb": text_nats / max(text_bytes, 1) / math.log(2.0),
        "tokens": total_tokens,
    }


# --- Tek kosu -------------------------------------------------------------------

def count_spikes(losses: list[float]) -> int:
    spikes = 0
    for i in range(10, len(losses)):
        window = float(np.median(losses[max(0, i - 25):i]))
        if losses[i] > window + 0.5 and losses[i] > 1.2 * window:
            spikes += 1
    return spikes


def run_one(name: str, lr: float, args: argparse.Namespace, data: SweepData,
            device: torch.device) -> dict:
    set_determinism(args.seed)
    config = make_config(args, data.vocab.total_size)
    model = CausalTransformer(config).to(device)
    optimizer = build_optimizer(name, model, lr, args, device)
    batcher = TokenBatcher(
        data.train_shards, args.seq, args.batch, mode="stream", seed=args.seed
    )
    autocast_ctx = make_autocast(device, args.dtype)

    losses: list[float] = []
    grad_norms: list[float] = []
    fwd_bwd_s: list[float] = []
    opt_s: list[float] = []
    data_s: list[float] = []
    nonfinite = 0
    tokens = 0
    model.train()
    started = time.perf_counter()
    for step in range(args.steps):
        mult = lr_multiplier(step, args.steps, args.warmup_steps, args.min_lr_ratio)
        for group in optimizer.param_groups:
            group["lr"] = group["_base_lr"] * mult
        t_data = time.perf_counter()
        inputs, targets = batcher.next_batch()
        inputs = inputs.to(device)
        targets = targets.to(device)
        data_s.append(time.perf_counter() - t_data)
        optimizer.zero_grad(set_to_none=True)
        t_fwd = time.perf_counter()
        with autocast_ctx():
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
            )
        loss.backward()
        fwd_bwd_s.append(time.perf_counter() - t_fwd)
        tokens += inputs.numel()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        grad_value = float(grad_norm)
        loss_value = float(loss.detach())
        if not math.isfinite(grad_value) or not math.isfinite(loss_value):
            nonfinite += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        grad_norms.append(grad_value)
        losses.append(loss_value)
        t_opt = time.perf_counter()
        optimizer.step()
        opt_s.append(time.perf_counter() - t_opt)
    train_s = time.perf_counter() - started

    eval_started = time.perf_counter()
    val = evaluate(model, data.val_shards["tr"] + data.val_shards["en"],
                   args, args.seed + 1000, data.bytes_lut, device, autocast_ctx)
    tr = evaluate(model, data.val_shards["tr"], args, args.seed + 2000,
                  data.bytes_lut, device, autocast_ctx)
    en = evaluate(model, data.val_shards["en"], args, args.seed + 3000,
                  data.bytes_lut, device, autocast_ctx)
    eval_s = time.perf_counter() - eval_started
    current_rss, peak_rss = rss_mb()

    def mean(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    record = {
        "event": "run", "optimizer": name, "lr": lr,
        "steps": args.steps, "seed": args.seed, "seq": args.seq,
        "batch": args.batch, "tokens": tokens,
        "params": sum(p.numel() for p in model.parameters()),
        "ns_steps": args.ns_steps if name in ("muon", "normuon") else None,
        "val_loss": round(val["loss"], 5),
        "val_bpb": round(val["bpb"], 5),
        "tr_loss": round(tr["loss"], 5), "tr_bpb": round(tr["bpb"], 5),
        "en_loss": round(en["loss"], 5), "en_bpb": round(en["bpb"], 5),
        "val_tokens": val["tokens"],
        "tokens_per_s": round(tokens / max(train_s, 1e-9), 1),
        "opt_step_ms": round(1e3 * (mean(opt_s) or 0.0), 3),
        "fwd_bwd_ms": round(1e3 * (mean(fwd_bwd_s) or 0.0), 3),
        "data_ms": round(1e3 * (mean(data_s) or 0.0), 3),
        "grad_norm_mean": round(mean(grad_norms), 5) if grad_norms else None,
        "grad_norm_max": round(max(grad_norms), 5) if grad_norms else None,
        "loss_first": round(losses[0], 5) if losses else None,
        "loss_last20": round(mean(losses[-20:]), 5) if losses else None,
        "loss_spikes": count_spikes(losses),
        "nonfinite": nonfinite,
        "rss_mb": round(current_rss, 1) if current_rss is not None else None,
        "peak_rss_mb": round(peak_rss, 1) if peak_rss is not None else None,
        "train_s": round(train_s, 2), "eval_s": round(eval_s, 2),
        "device": str(device),
        "loss_curve": losses[:: max(1, len(losses) // 40)],
    }
    return record


# --- Ana akis -------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16",
                                           "float16"), default="auto")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999),
                        metavar=("B1", "B2"))
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--scale-momentum", type=float, default=0.9)
    parser.add_argument("--adam-lr", type=float, default=3e-4,
                        help="Muon/NorMuon yardimci AdamW gruplarinin LR'i")
    parser.add_argument("--ns-steps", type=int, choices=(3, 5), default=5)
    parser.add_argument("--optimizers", default=",".join(OPTIMIZER_NAMES),
                        help=f"virgullu secim: {', '.join(OPTIMIZER_NAMES)}")
    parser.add_argument("--lr-grid", default=None,
                        help="tum secilen optimizerlar icin virgullu LR listesi "
                             "(varsayilan: optimizer basina dogal izgara)")
    # Kucuk CPU modeli (~2.5M).
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=2)
    parser.add_argument("--ffn-dim", type=int, default=352)
    # Veri.
    parser.add_argument("--data-root", type=Path,
                        default=ROOT / "data" / "tokenized_v7")
    parser.add_argument("--vocab", type=Path,
                        default=ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab")
    parser.add_argument("--domains", nargs="+", default=("tr/general", "en/general"))
    parser.add_argument("--shards-per-domain", type=int, default=2)
    parser.add_argument("--val-tokens", type=int, default=100_000)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "checkpoints" / "optimizer_sweep" / "results.jsonl")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_threads(args.threads, args.device)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(args.seed)

    data = load_data(args)
    print(f"veri: {len(data.train_shards)} egitim shard, "
          f"{data.total_train_tokens} token; val TR/EN shard: "
          f"{len(data.val_shards['tr'])}/{len(data.val_shards['en'])}")
    config = make_config(args, data.vocab.total_size)
    print(f"model: {config.parameter_count} parametre (d_model={args.d_model}, "
          f"katman={args.n_layers}, ffn={args.ffn_dim}, seq={args.seq})")
    print(f"cihaz: {device} | steps={args.steps} batch={args.batch} "
          f"token butcesi={args.steps * args.batch * args.seq}")

    names = [name.strip() for name in args.optimizers.split(",") if name.strip()]
    for name in names:
        if name not in OPTIMIZER_NAMES:
            raise SystemExit(f"bilinmeyen optimizer: {name}")
    if args.lr_grid:
        grid_override = tuple(float(x) for x in args.lr_grid.split(","))
    else:
        grid_override = None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    with open(args.out, "w", encoding="utf-8") as handle:
        for name in names:
            grid = grid_override or DEFAULT_LR_GRIDS[name]
            for lr in grid:
                record = run_one(name, lr, args, data, device)
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"{name:8s} lr={lr:8.1e} | val {record['val_loss']:.4f} "
                    f"(TR BPB {record['tr_bpb']:.4f} / EN BPB {record['en_bpb']:.4f}) "
                    f"| tok/s {record['tokens_per_s']:.0f} "
                    f"| opt {record['opt_step_ms']:.1f} ms "
                    f"| fwd/bwd {record['fwd_bwd_ms']:.1f} ms "
                    f"| gnorm {record['grad_norm_mean']} "
                    f"| spike {record['loss_spikes']} nan {record['nonfinite']} "
                    f"| RSS {record['rss_mb']} MB"
                )

    print("\n== En iyi LR (val loss) ==")
    for name in names:
        rows = [r for r in records if r["optimizer"] == name]
        best = min(rows, key=lambda r: r["val_loss"])
        print(f"{name:8s} lr={best['lr']:8.1e} val={best['val_loss']:.4f} "
              f"TR BPB={best['tr_bpb']:.4f} EN BPB={best['en_bpb']:.4f}")
    print(f"\nsonuclar: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
