#!/usr/bin/env python
"""GEMM roofline: 50m/150m gercek egitim adiminda matmul sekilleri ve TFLOP/s.

Yontem:
- Model en iyi mevcut ayarla kurulur (fused RMSNorm, RoPE cache, bf16 autocast,
  varsayilan MHA yolu) ve gercek veriyle egitim adimi kosulur.
- torch.profiler (record_shapes=True) iki kez calisir: yalniz ileri, ve tam
  adim (ileri + kayip + geri + optimizer). mm/addmm cekirdek sureleri sekle
  gore toplanir; geri yayilim katkisi = tam - ileri (ayni sekilde fark).
- Her sekil icin FLOP = 2*M*N*K (yalnizca carpma-toplama muhasebesi); olculen
  TFLOP/s = FLOP / cekirdek suresi. Izole TFLOP/s ek kolon olarak ayni seklin
  tek basina matmul'u ile olculur (isinma + medyan).

ONEMLI: ncu/donanim sayaci yok. Bu bir ROOFLINE TAHMINIDIR; teorik tepe
51,8 TFLOPS BF16 tensor VARSAYIMIDIR (28 SM x 1024 FLOP/cevrim x 1,81 GHz).
Olculen sey yalnizca sure ve FLOP muhasebesidir.

Kullanim:
  python scripts/gemm_roofline.py --model 50m
  python scripts/gemm_roofline.py --model 150m --steps 3 --micro-iters 30
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.config import ModelConfig, get_model_config  # noqa: E402
from bozkurt.dataset import load_shards, split_train_validation  # noqa: E402
from bozkurt.dataset.native_batcher import NativeTokenBatcher, available as native_available  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402
from bozkurt.train import chunked_cross_entropy  # noqa: E402

# RTX 3060 / GA106, BF16 tensor, FP32 birikim VARSAYIMI (donanim sayaci yok):
# 28 SM x 1024 FLOP/cevrim x 1,81 GHz ~ 51,8 TFLOPS. Resmi spec degil, varsayim.
PEAK_TFLOPS = 51.8

MM_OPS = ("aten::mm", "aten::addmm")


def _mm_totals(prof: torch.profiler.profile) -> dict[tuple[int, int, int], dict]:
    """mm/addmm cekirdeklerini (M, K, N) sekline gore topla (self CUDA us)."""
    totals: dict[tuple[int, int, int], dict] = {}
    for ev in prof.key_averages(group_by_input_shape=True):
        if ev.key not in MM_OPS or ev.self_device_time_total <= 0:
            continue
        shapes = [s for s in ev.input_shapes if len(s) == 2]
        if len(shapes) < 2:
            continue
        a, b = shapes[-2], shapes[-1]
        key = (int(a[0]), int(a[1]), int(b[1]))
        slot = totals.setdefault(key, {"count": 0, "us": 0.0})
        slot["count"] += int(ev.count)
        slot["us"] += float(ev.self_device_time_total)
    return totals


def _expected_shapes(cfg: ModelConfig, tokens: int) -> list[dict]:
    """attention.py/ffn.py/transformer.py'deki dogrusal katmanlardan sekiller."""
    d, layers, ffn = cfg.d_model, cfg.n_layers, cfg.ffn_dim
    vocab = cfg.vocab_size
    spec: list[tuple[str, str, int, int, int, int]] = []
    per_layer = [
        ("qkv_proj", d, 3 * d),      # attention.py: qkv_proj (MHA yolu)
        ("out_proj", d, d),          # attention.py: out_proj
        ("gate_up", d, 2 * ffn),     # ffn.py: tek gate_up_proj GEMM'i
        ("down", ffn, d),            # ffn.py: down_proj
    ]
    rows = []
    for name, k, n in per_layer:
        rows.append(dict(gemm=name, phase="fwd", M=tokens, K=k, N=n, count=layers))
        rows.append(dict(gemm=name, phase="dgrad", M=tokens, K=n, N=k, count=layers))
        rows.append(dict(gemm=name, phase="wgrad", M=n, K=tokens, N=k, count=layers))
    rows.append(dict(gemm="logits", phase="fwd", M=tokens, K=d, N=vocab, count=1))
    rows.append(dict(gemm="logits", phase="dgrad", M=tokens, K=vocab, N=d, count=1))
    rows.append(dict(gemm="logits", phase="wgrad", M=vocab, K=tokens, N=d, count=1))
    return rows


def _microbench(shape: tuple[int, int, int], warmup: int, iters: int) -> float:
    """Tek matmul TFLOP/s (bf16, medyan). Bellek yetmezse NaN."""
    m, k, n = shape
    try:
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    except torch.OutOfMemoryError:
        return float("nan")
    for _ in range(warmup):
        torch.mm(a, b)
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        torch.mm(a, b)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    del a, b
    torch.cuda.empty_cache()
    flops = 2 * m * n * k
    return flops / (statistics.median(times) * 1e-3) / 1e12


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="50m")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "tokenized_v7")
    parser.add_argument("--vocab", type=Path, default=ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=3, help="profillenen adim sayisi")
    parser.add_argument("--micro-iters", type=int, default=30)
    parser.add_argument("--json", type=Path, help="sonuclari bu dosyaya da yaz")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA yok")
    if not native_available():
        raise SystemExit("native batcher yok")
    torch.manual_seed(17)

    from dataclasses import replace

    config = replace(get_model_config(args.model), fused_rms_norm=True, rope_cache=True)

    from bozkurt.dataset import Vocab
    from bozkurt.dataset.btid import fingerprint_of_vocab

    Vocab.load(args.vocab)
    shards = load_shards(args.data, expected_fingerprint=fingerprint_of_vocab(args.vocab))
    train_shards, _ = split_train_validation(shards)
    batcher = NativeTokenBatcher(train_shards, args.seq, args.batch, mode="stream", seed=17)

    device = torch.device("cuda")
    model = CausalTransformer(config).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=0.01, fused=True
    )
    tokens = args.batch * args.seq
    print(f"model={args.model} d_model={config.d_model} layers={config.n_layers} "
          f"ffn={config.ffn_dim} vocab={config.vocab_size} tokens/adim={tokens}")

    def step(with_backward: bool) -> None:
        inputs, targets = batcher.next_batch()
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs)
            if with_backward:
                loss = chunked_cross_entropy(logits, targets)
        if with_backward:
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    for _ in range(args.warmup):
        step(True)
    torch.cuda.synchronize()

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, record_shapes=True) as prof_fwd:
        for _ in range(args.steps):
            step(False)
    with torch.profiler.profile(activities=activities, record_shapes=True) as prof_full:
        for _ in range(args.steps):
            step(True)
    torch.cuda.synchronize()

    fwd = {k: {"count": v["count"] / args.steps, "us": v["us"] / args.steps}
           for k, v in _mm_totals(prof_fwd).items()}
    full = {k: {"count": v["count"] / args.steps, "us": v["us"] / args.steps}
            for k, v in _mm_totals(prof_full).items()}

    rows = _expected_shapes(config, tokens)
    micro_cache: dict[tuple[int, int, int], float] = {}
    if args.micro_iters > 0:
        # Profiler sonrasi GPU bosta kalip dustu; mikrobench oncesi saati rampala.
        warm_a = torch.randn(tokens, config.d_model, device=device, dtype=torch.bfloat16)
        warm_b = torch.randn(config.d_model, 2 * config.ffn_dim, device=device, dtype=torch.bfloat16)
        for _ in range(200):
            torch.mm(warm_a, warm_b)
        torch.cuda.synchronize()
        del warm_a, warm_b
    out_rows = []
    for row in rows:
        key = (row["M"], row["K"], row["N"])
        src = fwd if row["phase"] == "fwd" else full
        slot = src.get(key)
        if row["phase"] != "fwd" and slot is not None:
            base = fwd.get(key)
            if base is not None:
                slot = {"count": slot["count"] - base["count"],
                        "us": slot["us"] - base["us"]}
        count = slot["count"] if slot is not None else 0.0
        us = slot["us"] if slot is not None else float("nan")
        # Adet, beklenen katman sayisiyla eslesmeli; eslesmezse olcum eksik.
        flops = 2 * row["M"] * row["N"] * row["K"] * row["count"]
        tflops = flops / (us * 1e-6) / 1e12 if us and us > 0 else float("nan")
        if args.micro_iters > 0:
            if key not in micro_cache:
                micro_cache[key] = _microbench(key, 5, args.micro_iters)
            micro_measured = micro_cache[key]
        else:
            micro_measured = float("nan")
        out_rows.append({**row, "measured_count": count, "us": us, "flops": flops,
                         "tflops": tflops, "micro_tflops": micro_measured})

    print("\n| GEMM | Faz | M | K | N | adet (bek/olc) | GFLOP | ms | TFLOP/s | tepe % | izole TFLOP/s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in out_rows:
        print(f"| {r['gemm']} | {r['phase']} | {r['M']} | {r['K']} | {r['N']} | "
              f"{r['count']}/{r['measured_count']:g} | {r['flops'] / 1e9:.1f} | "
              f"{r['us'] / 1000:.3f} | {r['tflops']:.1f} | {100 * r['tflops'] / PEAK_TFLOPS:.1f} | "
              f"{r['micro_tflops']:.1f} |")

    for phase in ("fwd", "dgrad", "wgrad"):
        sel = [r for r in out_rows if r["phase"] == phase]
        flops = sum(r["flops"] for r in sel)
        us = sum(r["us"] for r in sel if r["us"] == r["us"])
        print(f"\n{phase}: {flops / 1e9:.0f} GFLOP, {us / 1000:.3f} ms, "
              f"{flops / (us * 1e-6) / 1e12:.1f} TFLOP/s (tepe %{100 * flops / (us * 1e-6) / 1e12 / PEAK_TFLOPS:.1f})")
    total_flops = sum(r["flops"] for r in out_rows)
    total_us = sum(r["us"] for r in out_rows)
    print(f"TOPLAM (projeksiyon GEMM'leri): {total_flops / 1e9:.0f} GFLOP, "
          f"{total_us / 1000:.3f} ms, {total_flops / (total_us * 1e-6) / 1e12:.1f} TFLOP/s")

    if args.json:
        payload = {
            "model": args.model, "batch": args.batch, "seq": args.seq,
            "peak_tflops_assumption": PEAK_TFLOPS, "rows": out_rows,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "bf16_reduced_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "fp16_reduced_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nJSON: {args.json}")


if __name__ == "__main__":
    main()
