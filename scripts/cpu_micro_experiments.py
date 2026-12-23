"""CPU mikro-model deneyleri: loop/depth/width davranisi (GPU'suz laboratuvar).

Gorevler: associative recall, copy-reverse, toplama (uzunluk genelleme).
Varyantlar: kontrol, loop2, loop3, deep-narrow, wide-shallow (~1M param).
Olculenler: cevap-token kaybi, gorev dogrulugu, gradyan normu (kirpma oncesi),
duvar suresi. Bu sonuclar mekanik davranisi gosterir; 150M kalitesinin
kaniti degildir (bkz. docs/research/experiments/).

Kullanim: python scripts/cpu_micro_experiments.py [--steps 1200] [--quick]
"""

import argparse
import json
import math
import sys
import time
from dataclasses import replace

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, "src")

from bozkurt.config import ModelConfig  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402

VOCAB = 512
BOS, SEP, QUERY, EQ, EOS = 0, 61, 60, 62, 63


def make_config(d, layers, heads, ffn, loop=1):
    return ModelConfig(
        d_model=d, n_layers=layers, n_heads=heads, ffn_dim=ffn,
        vocab_size=VOCAB, max_seq_len=128, loop_count=loop,
    )


def param_count(cfg) -> int:
    with torch.device("meta"):
        model = CausalTransformer(cfg)
    return sum(p.numel() for p in model.parameters())


def gen_recall(rng, batch):
    keys = rng.choice(np.arange(10, 30), size=(batch, 5), replace=True)
    vals = rng.integers(30, 55, size=(batch, 5))
    qpos = rng.integers(0, 5, size=batch)
    qkey = keys[np.arange(batch), qpos]
    qval = vals[np.arange(batch), qpos]
    seq = np.zeros((batch, 13), dtype=np.int64)
    seq[:, 0] = BOS
    seq[:, 1:11:2] = keys
    seq[:, 2:11:2] = vals
    seq[:, 11] = QUERY
    seq[:, 12] = qkey
    mask = np.zeros((batch, 13), dtype=bool)
    mask[:, 12] = True  # son konumun hedefi (12->13 kaymasi) cevap
    full = np.concatenate([seq, qval[:, None]], axis=1)
    return full, mask


def gen_reverse(rng, batch, length=8):
    data = rng.integers(10, 40, size=(batch, length))
    seq = np.concatenate(
        [np.full((batch, 1), BOS), data, np.full((batch, 1), SEP), data[:, ::-1], np.full((batch, 1), EOS)],
        axis=1)
    mask = np.zeros((batch, seq.shape[1] - 1), dtype=bool)
    mask[:, length + 1:] = True  # ters cevrilen bolumun hedefleri
    return seq, mask


def gen_add(rng, batch, lo=3, hi=5):
    lengths = rng.integers(lo, hi + 1, size=batch)
    rows = []
    maxlen = hi
    for i in range(batch):
        n = int(lengths[i])
        a = rng.integers(10 ** (n - 1), 10 ** n)
        b = rng.integers(10 ** (n - 1), 10 ** n)
        da = [10 + int(ch) for ch in str(a)]
        db = [10 + int(ch) for ch in str(b)]
        ds = [10 + int(ch) for ch in str(a + b)]
        rows.append((da, db, ds))
    total_len = 1 + maxlen + 1 + maxlen + 1 + (maxlen + 1) + 1
    seq = np.full((batch, total_len), EOS, dtype=np.int64)
    mask = np.zeros((batch, total_len - 1), dtype=bool)
    for i, (da, db, ds) in enumerate(rows):
        toks = [BOS] + da + [SEP] + db + [EQ]
        pos = len(toks)
        row = toks + ds + [EOS]
        seq[i, :len(row)] = row
        # cevap baslangici EQ sonrasi; hedef maskesi kaydirilmis konumda
        mask[i, pos - 1:pos - 1 + len(ds) + 1] = True
    return seq, mask


def masked_loss(logits, seq, mask):
    lp = logits[:, :-1].float()
    targets = torch.from_numpy(np.asarray(seq[:, 1:]))
    ce = F.cross_entropy(lp.reshape(-1, lp.shape[-1]), targets.reshape(-1), reduction="none")
    ce = ce.reshape(targets.shape)
    return (ce * mask).sum() / mask.sum().clamp_min(1)


def accuracy(model, gen_fn, rng, batches=10, batch=64):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for _ in range(batches):
            seq, mask = gen_fn(rng, batch)
            logits = model(torch.from_numpy(seq))
            pred = logits[:, :-1].argmax(-1).numpy()
            tgt = seq[:, 1:]
            sel = mask
            correct += int((pred[sel] == tgt[sel]).sum())
            total += int(sel.sum())
    model.train()
    return correct / max(total, 1)


def gen_add_fixed(rng, batch, n_digits):
    def _g(r, b):
        return gen_add(r, b, lo=n_digits, hi=n_digits)
    return _g


def train_variant(name, cfg, task, steps, seed):
    rng_data = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = CausalTransformer(cfg)
    n_params = param_count(cfg)
    base_lr = 1.5e-3 if name.endswith("_lr05") else 3e-3
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    gen = {"recall": gen_recall, "reverse": gen_reverse, "add": gen_add}[task]
    grad_norms = []
    losses = []
    t0 = time.time()
    model.train()
    for step in range(steps):
        lr = base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, steps))))
        for g in opt.param_groups:
            g["lr"] = lr
        seq, mask = gen(rng_data, 64)
        ids = torch.from_numpy(seq)
        logits = model(ids)
        loss = masked_loss(logits, seq, torch.from_numpy(mask))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_norms.append(float(gn))
        opt.step()
        if (step + 1) % 200 == 0:
            losses.append(round(float(loss.detach()), 4))
    wall = time.time() - t0
    rng_eval = np.random.default_rng(seed + 999)
    acc = accuracy(model, gen, rng_eval)
    extra = {}
    if task == "add":
        extra["add_len5_acc"] = accuracy(model, gen_add_fixed(rng_eval, 64, 5), rng_eval)
        extra["add_len9_acc"] = accuracy(model, gen_add_fixed(rng_eval, 64, 9), rng_eval)
    return {
        "variant": name, "task": task, "params": n_params,
        "final_loss": losses[-1] if losses else None, "losses": losses,
        "answer_accuracy": round(acc, 4),
        "grad_norm_mean": round(float(np.mean(grad_norms)), 3),
        "grad_norm_max": round(float(np.max(grad_norms)), 3),
        "grad_norm_last100_mean": round(float(np.mean(grad_norms[-100:])), 3),
        "wall_seconds": round(wall, 1), **extra,
    }


def main():
    parser = argparse.ArgumentParser(description="CPU mikro-model deneyleri")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--quick", action="store_true", help="300 adim varyantlar")
    parser.add_argument("--tasks", nargs="+", default=("recall", "reverse", "add"))
    parser.add_argument("--only", nargs="+", default=None,
                        help="yalnizca bu varyantlar (virgul olunumlu liste)")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    steps = 300 if args.quick else args.steps

    variants = {
        "control_d128_L6": make_config(128, 6, 4, 352),
        "loop2": make_config(128, 6, 4, 352, loop=2),
        "loop3": make_config(128, 6, 4, 352, loop=3),
        "loop2_detach": make_config(128, 6, 4, 352, loop=2),
        "loop3_detach": make_config(128, 6, 4, 352, loop=3),
        "loop2_lr05": make_config(128, 6, 4, 352, loop=2),
        "loop3_lr05": make_config(128, 6, 4, 352, loop=3),
        "deep_d96_L12": make_config(96, 12, 3, 264),
        "wide_d192_L3": make_config(192, 3, 6, 528),
    }
    variants["loop2_detach"] = replace(variants["loop2_detach"], loop_detach_between=True)
    variants["loop3_detach"] = replace(variants["loop3_detach"], loop_detach_between=True)
    if args.only:
        variants = {k: v for k, v in variants.items() if k in args.only}
    results = []
    for task in args.tasks:
        for name, cfg in variants.items():
            row = train_variant(name, cfg, task, steps, seed=1234)
            results.append(row)
            print(f"[{task}] {name}: params={row['params']/1e6:.2f}M "
                  f"loss={row['final_loss']} acc={row['answer_accuracy']} "
                  f"gnorm_mean={row['grad_norm_mean']} max={row['grad_norm_max']} "
                  f"wall={row['wall_seconds']}s {args2extra(row)}", flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1)
    print("MIKRO_DENEY_TAMAM")


def args2extra(row):
    return " ".join(f"{k}={v}" for k, v in row.items()
                    if k.startswith("add_len"))


if __name__ == "__main__":
    main()
