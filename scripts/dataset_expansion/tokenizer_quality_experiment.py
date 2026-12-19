"""Tokenizer kalite deneyi v2: 50M/150M, cok-seed, TR/EN ayrik BPB, MFU.

Rejimler:
- equal_flop  : sabit FLOP butcesi (adim = butce / (6*N*batch*seq))
- equal_text  : her vocab ayni metni tam 1 epoch gorur
- equal_params: referans vocab'in toplam parametre sayisina ffn ayarlanarak
                yaklastirilir (yaklasim; delta_emb/(2*d*layers) ffn'den dusulur)
- equal_wallclock: sabit adim sayisi (duvar saati ~ adim x adim suresi; adim
                suresi vocab ile degistigi icin yaklasiktir)

Metrikler: BPB (TR/EN/alan ayri), val loss, tokens/s, bytes/s, FLOP/s, MFU,
peak VRAM. --spike-log ile adim bazinda loss/grad-norm kaydedilir.

Kullanim:
  python scripts/dataset_expansion/tokenizer_quality_experiment.py \
    --train-dir <metin> --eval-dir <tr/en alt dizinli> --vocabs 8000 16000 24000 32000 \
    --model-size 50m --seeds 0 1 --regime equal_flop --out-json <json>
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.config import get_model_config  # noqa: E402
from bozkurt.dataset.vocab import Vocab  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402

TOKENIZER = Path(r"D:\projects\bozkurt-dataset\native\target\release\tokenizer.exe")
PEAK_TFLOPS = {"fp32": 12.74, "bf16": 25.6, "fp16": 65.0}  # 3060 fp32/bf16; T4 fp16 yaklasik tepe


def read_text(directory: Path) -> str:
    return "\n\n".join(p.read_text(encoding="utf-8", errors="replace")
                      for p in sorted(directory.rglob("*.txt")))


def read_lang_splits(directory: Path) -> dict[str, str]:
    subdirs = [d for d in sorted(directory.iterdir()) if d.is_dir()]
    if subdirs:
        return {d.name: read_text(d) for d in subdirs}
    return {"all": read_text(directory)}


def train_bpe(train_dir: Path, out: Path, size: int) -> None:
    if out.exists():
        return
    proc = subprocess.run([str(TOKENIZER), "train-bpe", str(train_dir), str(out), str(size), "8192"],
                          capture_output=True, text=True)
    if proc.returncode:
        raise SystemExit(proc.stderr[-800:])


def windows(tokens: np.ndarray, seq: int, batch: int, rng: random.Random, steps: int):
    span = seq * batch
    if len(tokens) <= span:
        raise SystemExit("train token sayisi pencere icin yetersiz")
    for _ in range(steps):
        start = rng.randrange(0, len(tokens) - span - 1)
        chunk = tokens[start:start + span + 1]
        x = chunk[:-1].reshape(batch, seq).astype(np.int64)
        y = chunk[1:].reshape(batch, seq).astype(np.int64)
        yield torch.from_numpy(x), torch.from_numpy(y)


def evaluate(model, tokens: np.ndarray, seq: int, batch: int, nbytes: int, device, autocast_dtype, ce_mode="naive"):
    model.eval()
    total_loss, total = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(tokens) - seq - 1, batch * seq):
            chunk = tokens[start:start + seq * batch + 1]
            if len(chunk) < seq * batch + 1:
                break
            x = torch.from_numpy(chunk[:-1].reshape(batch, seq).astype(np.int64)).to(device)
            y = torch.from_numpy(chunk[1:].reshape(batch, seq).astype(np.int64)).to(device)
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                if ce_mode == "chunked":
                    from bozkurt.train import chunked_cross_entropy_from_hidden
                    hidden = model.hidden_states(x)
                    loss = chunked_cross_entropy_from_hidden(hidden, model.token_embedding.weight, y)
                else:
                    logits = model(x)
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            total_loss += float(loss) * y.numel()
            total += y.numel()
    mean_nats = total_loss / max(1, total)
    tokens_per_byte = total / nbytes
    return mean_nats, mean_nats * tokens_per_byte / math.log(2)  # BPB (bit/bayt)


def main() -> int:
    ap = argparse.ArgumentParser(description="Tokenizer kalite deneyi v2")
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True, help="tr/en alt dizinleri veya duz metin")
    ap.add_argument("--eval-domain", action="append", default=[],
                    help="ek degerlendirme: ad=dizin (or. math=D:\\...\\filtered\\en\\math)")
    ap.add_argument("--vocabs", nargs="+", type=int, default=[8000, 12000, 16000, 24000, 32000])
    ap.add_argument("--model-size", choices=("tiny", "50m", "150m"), default="tiny")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--regime", choices=("equal_flop", "equal_text", "equal_params", "equal_wallclock"),
                    default="equal_flop")
    ap.add_argument("--flop-budget", type=float, default=4.2e14)
    ap.add_argument("--steps", type=int, default=1200, help="equal_wallclock icin adim sayisi")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32")
    ap.add_argument("--ce-mode", choices=("naive", "chunked"), default="naive",
                    help="chunked: LM basini parca parca hesaplar (logit matrisi materialize edilmez)")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--spike-log", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=None)
    args = ap.parse_args()

    work = args.work or (Path(r"C:\Users\agnes\AppData\Local\Temp\opencode") / "tok_quality")
    work.mkdir(parents=True, exist_ok=True)
    train_text = read_text(args.train_dir)
    train_dir = work / "train_text"
    if not train_dir.exists():
        train_dir.mkdir(parents=True)
        (train_dir / "train.txt").write_text(train_text, encoding="utf-8")
    train_bytes = len(train_text.encode("utf-8"))
    eval_sets = read_lang_splits(args.eval_dir)
    for spec in args.eval_domain:
        name, _, path = spec.partition("=")
        eval_sets[name] = read_text(Path(path))
    eval_bytes = {k: len(v.encode("utf-8")) for k, v in eval_sets.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast_dtype = (torch.bfloat16 if args.precision == "bf16" else torch.float16) \
        if (args.precision in ("bf16", "fp16") and device.type == "cuda") else None
    print(f"device {device} precision {args.precision} model {args.model_size} regime {args.regime}")

    results = []
    for v in args.vocabs:
        vocab_path = work / f"bpe_{v}.vocab"
        train_bpe(train_dir, vocab_path, v)
        vocab = Vocab.load(vocab_path)
        train_tokens = np.asarray(vocab.encode(train_text), dtype=np.uint16)
        eval_tokens = {k: np.asarray(vocab.encode(t), dtype=np.uint16) for k, t in eval_sets.items()}
        base = get_model_config("50m" if args.model_size == "50m" else "150m") \
            if args.model_size != "tiny" else None
        if base is None:
            base = get_model_config("50m")
            base = dataclasses.replace(base, d_model=256, n_layers=4, n_heads=4, ffn_dim=1024)
        config = dataclasses.replace(base, vocab_size=vocab.total_size, max_seq_len=args.seq)
        for seed in args.seeds:
            if args.regime == "equal_params":
                ref = args.vocabs[0]
                delta = (v - ref) * config.d_model
                ffn = config.ffn_dim - int(delta / (2 * config.d_model * config.n_layers))
                config = dataclasses.replace(config, ffn_dim=max(128, ffn))
            torch.manual_seed(seed)
            model = CausalTransformer(config).to(device)
            n_params = sum(p.numel() for p in model.parameters())
            steps_epoch = len(train_tokens) // (args.batch * args.seq)
            if args.regime == "equal_text":
                steps = max(50, steps_epoch)
            elif args.regime == "equal_wallclock":
                steps = args.steps
            else:  # equal_flop (ve equal_params ayni FLOP butcesini kullanir)
                steps = max(50, int(args.flop_budget / (6 * n_params * args.batch * args.seq)))
            optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            warmup = max(10, steps // 20)

            def lr_factor(s: int) -> float:
                if s < warmup:
                    return (s + 1) / warmup
                progress = min(1.0, (s - warmup) / max(1, steps - warmup))
                return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

            sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_factor)
            scaler = torch.amp.GradScaler("cuda", enabled=(autocast_dtype == torch.float16)) \
                if device.type == "cuda" else None
            rng = random.Random(seed)
            model.train()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            spike_rows = []
            t0 = time.time()
            for step, (x, y) in enumerate(windows(train_tokens, args.seq, args.batch, rng, steps)):
                x, y = x.to(device), y.to(device)
                with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    if args.ce_mode == "chunked":
                        from bozkurt.train import chunked_cross_entropy_from_hidden
                        hidden = model.hidden_states(x)
                        loss = chunked_cross_entropy_from_hidden(hidden, model.token_embedding.weight, y)
                    else:
                        logits = model(x)
                        loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), y.reshape(-1))
                optim.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optim)
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    scaler.step(optim)
                    scaler.update()
                else:
                    loss.backward()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    optim.step()
                sched.step()
                if args.spike_log:
                    spike_rows.append((step, float(loss), gnorm, optim.param_groups[0]["lr"],
                                       int(y.max()), float(y.float().mean())))
            train_time = time.time() - t0
            row = {
                "vocab": v, "seed": seed, "params": n_params, "steps": steps,
                "train_tokens": int(steps * args.batch * args.seq),
                "train_s": round(train_time, 1),
                "tokens_per_s": round(steps * args.batch * args.seq / train_time, 0),
                "bytes_per_s": round(steps * args.batch * args.seq / train_time * train_bytes / len(train_tokens), 0),
                "est_flops": 6 * n_params * args.batch * args.seq * steps,
            }
            row["flops_per_s"] = round(row["est_flops"] / train_time, 0)
            row["mfu"] = round(row["flops_per_s"] / (PEAK_TFLOPS["bf16" if autocast_dtype else "fp32"] * 1e12), 4)
            row["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1) if device.type == "cuda" else 0
            for name, toks in eval_tokens.items():
                mean_nats, bpb = evaluate(model, toks, args.seq, args.batch, eval_bytes[name], device, autocast_dtype, args.ce_mode)
                row[f"val_loss_{name}"] = round(mean_nats, 4)
                row[f"bpb_{name}"] = round(bpb, 4)
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if args.spike_log:
                with open(args.spike_log, "a", newline="", encoding="utf-8") as fh:
                    wr = csv.writer(fh)
                    if fh.tell() == 0:
                        wr.writerow(["vocab", "seed", "step", "loss", "grad_norm", "lr", "max_token", "mean_token"])
                    wr.writerows((v, seed, *r) for r in spike_rows)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"config": {
            "model_size": args.model_size, "regime": args.regime, "seeds": args.seeds,
            "seq": args.seq, "batch": args.batch, "lr": args.lr, "precision": args.precision,
            "flop_budget": args.flop_budget, "train_bytes": train_bytes,
            "eval_bytes": eval_bytes, "metric": "BPB bit/bayt"},
            "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("yazildi:", args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


