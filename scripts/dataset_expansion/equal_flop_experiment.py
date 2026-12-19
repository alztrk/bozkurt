"""Esit-FLOP ogrenme kalitesi deneyi (kucuk olcek, yerel GPU).

Protokol: ayni METIN butcesi (bayt), ayni gomme-disi mimari (d_model, katman,
head, ffn sabit), farkli vocab boyutlari. Her vocab icin 1 epoch metin egitimi.
Ana metrik: bit/bayt (BPB) = val_loss (nat/token) * token/bayt. BPB
tokenizer'dan bagimsizdir; "esit metin = esit FLOP degil, yaklasik esit FLOP"
icin adim sayisi token sayisina gore ayarlanir ve FLOP tahmini raporlanir.

Kullanim:
  python scripts/dataset_expansion/equal_flop_experiment.py \
    --train-dir <metin> --eval-dir <metin> --out-json docs/equal_flop_results.json \
    --vocabs 8000 16000 24000 32000 --max-steps 1500
"""

from __future__ import annotations

import argparse
import json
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

from bozkurt.config import ModelConfig  # noqa: E402
from bozkurt.dataset.vocab import Vocab  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402

TOKENIZER = Path(r"D:\projects\bozkurt-dataset\native\target\release\tokenizer.exe")
EOS = 257


def read_text(directory: Path) -> str:
    return "\n\n".join(p.read_text(encoding="utf-8", errors="replace")
                      for p in sorted(directory.rglob("*.txt")))


def train_vocab(train_text_path: Path, out: Path, size: int) -> None:
    proc = subprocess.run([str(TOKENIZER), "train-bpe", str(train_text_path.parent),
                           str(out), str(size), "8192"],
                          capture_output=True, text=True)
    if proc.returncode:
        raise SystemExit(proc.stderr[-800:])


def encode_all(vocab: Vocab, text: str) -> np.ndarray:
    ids = np.asarray(vocab.encode(text), dtype=np.uint16)
    return ids


def windows(tokens: np.ndarray, seq: int, batch: int, rng: random.Random, steps: int):
    for _ in range(steps):
        start = rng.randrange(0, max(1, len(tokens) - seq - 1))
        chunk = tokens[start:start + seq * batch + 1]
        if len(chunk) < seq * batch + 1:
            continue
        x = chunk[:-1].reshape(batch, seq).astype(np.int64)
        y = chunk[1:].reshape(batch, seq).astype(np.int64)
        yield torch.from_numpy(x), torch.from_numpy(y)


def main() -> int:
    ap = argparse.ArgumentParser(description="Esit-FLOP ogrenme kalitesi deneyi")
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--vocabs", nargs="+", type=int, default=[8000, 16000, 24000, 32000])
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--equal-text", action="store_true",
                    help="her vocab tam 1 epoch metin gorur (adim = token/(batch*seq))")
    ap.add_argument("--flop-budget", type=float, default=None,
                    help="esit FLOP butcesi: adim = butce / (6*N*batch*seq)")
    args = ap.parse_args()

    work = args.work or (Path(r"C:\Users\agnes\AppData\Local\Temp\opencode") / "equal_flop")
    work.mkdir(parents=True, exist_ok=True)
    train_text = read_text(args.train_dir)
    eval_text = read_text(args.eval_dir)
    train_path = work / "train.txt"
    train_path.write_text(train_text, encoding="utf-8")
    eval_bytes = len(eval_text.encode("utf-8"))
    train_bytes = len(train_text.encode("utf-8"))
    print(f"train {train_bytes/1e6:.1f} MB, eval {eval_bytes/1e6:.1f} MB")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    results = []
    for v in args.vocabs:
        vocab_path = work / f"bpe_{v}.vocab"
        t0 = time.time()
        if not vocab_path.exists():
            train_vocab(train_path, vocab_path, v)
        vocab_time = time.time() - t0
        vocab = Vocab.load(vocab_path)
        train_tokens = encode_all(vocab, train_text)
        eval_tokens = encode_all(vocab, eval_text)
        # Esit metin: ayni metni kapsayacak adim sayisi (tokens / (batch*seq))
        steps_for_epoch = len(train_tokens) // (args.batch * args.seq)
        config = ModelConfig(d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                              ffn_dim=args.ffn, vocab_size=vocab.total_size,
                              max_seq_len=args.seq, n_kv_heads=args.heads)
        torch.manual_seed(args.seed)
        model = CausalTransformer(config).to(device)
        n_params_now = sum(p.numel() for p in model.parameters())
        if args.flop_budget is not None:
            steps = max(50, int(args.flop_budget / (6 * n_params_now * args.batch * args.seq)))
        elif args.equal_text:
            steps = max(50, steps_for_epoch)
        else:
            steps = min(args.max_steps, max(50, steps_for_epoch))
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        warmup = max(10, steps // 20)

        def lr_factor(s: int) -> float:
            if s < warmup:
                return (s + 1) / warmup
            progress = min(1.0, (s - warmup) / max(1, steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_factor)
        rng = random.Random(args.seed)
        t0 = time.time()
        model.train()
        torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
        for step, (x, y) in enumerate(windows(train_tokens, args.seq, args.batch, rng, steps)):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, config.vocab_size), y.reshape(-1))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            if step % 250 == 0:
                print(f"  V={v} step {step}/{steps} loss {loss.item():.4f}", flush=True)
        train_time = time.time() - t0
        model.eval()
        with torch.no_grad():
            total_loss, total = 0.0, 0
            for start in range(0, len(eval_tokens) - args.seq - 1, args.batch * args.seq):
                chunk = eval_tokens[start:start + args.seq * args.batch + 1]
                if len(chunk) < args.seq * args.batch + 1:
                    break
                x = torch.from_numpy(chunk[:-1].reshape(args.batch, args.seq).astype(np.int64)).to(device)
                y = torch.from_numpy(chunk[1:].reshape(args.batch, args.seq).astype(np.int64)).to(device)
                logits = model(x)
                total_loss += float(F.cross_entropy(logits.reshape(-1, config.vocab_size), y.reshape(-1))) * y.numel()
                total += y.numel()
        val_loss = total_loss / max(1, total)
        tokens_per_byte = total / eval_bytes
        nats_per_byte = val_loss * tokens_per_byte
        bpb_bits = nats_per_byte / np.log(2)  # bit/bayt: tokenizer'dan bagimsiz
        # FLOP tahmini: 6*N*token (ileri+geri)
        n_params = sum(p.numel() for p in model.parameters())
        flops = 6 * n_params * args.batch * args.seq * steps
        peak_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0
        results.append({
            "vocab": v, "vocab_train_s": round(vocab_time, 1), "vocab_bytes": vocab_path.stat().st_size,
            "params": n_params, "train_tokens": int(len(train_tokens)),
            "eval_tokens": int(len(eval_tokens)), "tokens_per_byte": round(tokens_per_byte, 4),
            "steps": steps, "train_s": round(train_time, 1),
            "val_loss_nats": round(val_loss, 4), "bpb": round(bpb_bits, 4),
            "est_flops": f"{flops:.3e}", "peak_vram_mb": round(peak_mb, 1),
        })
        print(json.dumps(results[-1], ensure_ascii=False))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps({"protocol": {
            "text_budget_bytes": train_bytes, "eval_bytes": eval_bytes,
            "arch": {"d_model": args.d_model, "layers": args.layers, "heads": args.heads,
                     "ffn": args.ffn, "seq": args.seq, "batch": args.batch},
            "metric": "bits per byte (held-out), lower is better",
            "equal_text": args.equal_text, "flop_budget": args.flop_budget,
            "note": "adim sayisi: esit FLOP butcesi > esit metin > varsayilan"},
            "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("yazildi:", args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
