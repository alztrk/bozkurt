#!/usr/bin/env python
"""Kucuk GEMM ayarlarinin A/B olcumu (ABBA, 200 adim, ayni seed).

Karsilastirilan kollar:
- base: en iyi mevcut ayar (native veri, fused RMSNorm, RoPE cache, bf16, b8 s512)
- bf16red_off: torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
- fp16red_off: torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
  (bu torch surumunde torch.backends.cublas yok; bayrak matmul altinda)
- ws_16_8 / ws_4096_8: CUBLAS_WORKSPACE_CONFIG ortam degiskeni (yeni surec gerekir)
- batch4 / batch16 / seq256: farkli batch ve sira uzunlugu

Her karsilastirma ABBA sirasinda ayri sureclerde kosar (CUBLAS workspace
degiskeni ancak surec basinda etkilidir). Sonuc: log araliklarindan ilk
(isinma) aralik atilir, kalanlarin medyani; tum aralik degerleri de saklanir.

Kullanim:
  python scripts/gemm_ablation.py --driver --model 50m
  python scripts/gemm_ablation.py --arm bf16red_off --model 50m   (tek kol)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ARMS: dict[str, dict] = {
    "base": {},
    "bf16red_off": {"bf16red": False},
    "fp16red_off": {"fp16red": False},
    "ws_16_8": {"env": {"CUBLAS_WORKSPACE_CONFIG": ":16:8"}},
    "ws_4096_8": {"env": {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}},
    "batch4": {"batch": 4},
    "batch16": {"batch": 16},
    "seq256": {"seq": 256},
}

# ABBA karsilastirma ciftleri (A=referans, B=degisken).
PAIRS = [
    ("base", "bf16red_off"),
    ("base", "fp16red_off"),
    ("ws_16_8", "ws_4096_8"),
    ("base", "batch4"),
    ("base", "batch16"),
    ("base", "seq256"),
]


def run_one(arm: str, model: str, steps: int) -> dict:
    """Tek kolu 200 adim kosar ve log araliklarindan tok/s dondurur."""
    import torch

    from bozkurt.config import get_model_config
    from bozkurt.train import TrainSettings, train

    spec = ARMS[arm]
    if spec.get("bf16red") is False:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if spec.get("fp16red") is False:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    batch = spec.get("batch", 8)
    seq = spec.get("seq", 512)

    with tempfile.TemporaryDirectory(prefix=f"gemm_ab_{arm}_") as tmp:
        tmp_path = Path(tmp)
        settings = TrainSettings(
            data_dir=ROOT / "data" / "tokenized_v7",
            vocab=ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab",
            output=tmp_path / "model.pt",
            metrics_path=tmp_path / "metrics.jsonl",
            steps=steps,
            model_size=model,
            model_config_override=replace(
                get_model_config(model), fused_rms_norm=True, rope_cache=True
            ),
            sequence_length=seq,
            batch_size=batch,
            data_engine="native",
            eval_interval=0,
            checkpoint_interval=0,
            log_interval=50,
            seed=17,
        )
        train(settings)
        records = [
            json.loads(line)
            for line in settings.metrics_path.read_text(encoding="utf-8").splitlines()
        ]
    train_records = [r for r in records if r.get("event") == "train"]
    tps = [r["tokens_per_second"] for r in train_records]
    peak = [r.get("peak_vram_gib") for r in train_records if "peak_vram_gib" in r]
    return {
        "arm": arm, "model": model, "batch": batch, "seq": seq, "steps": steps,
        "tokens_per_second": tps,
        "median_tps": statistics.median(tps[1:]) if len(tps) > 1 else tps[0],
        "peak_vram_gib": peak[-1] if peak else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=sorted(ARMS))
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--model", default="50m")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.driver:
        results = []
        for a, b in PAIRS:
            for arm in (a, b, b, a):
                env = dict(os.environ)
                env.update(ARMS[arm].get("env", {}))
                cmd = [sys.executable, str(Path(__file__).resolve()),
                       "--arm", arm, "--model", args.model, "--steps", str(args.steps)]
                proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
                if proc.returncode != 0:
                    print(proc.stdout[-2000:])
                    print(proc.stderr[-2000:], file=sys.stderr)
                    raise SystemExit(f"kol basarisiz: {arm}")
                payload = json.loads(proc.stdout.strip().splitlines()[-1])
                results.append(payload)
                print(f"{arm:12s} medyan {payload['median_tps']:9.0f} tok/s  "
                      f"araliklar {[round(v) for v in payload['tokens_per_second']]}  "
                      f"VRAM {payload['peak_vram_gib']:.2f} GiB", flush=True)
        if args.out:
            args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        return

    if not args.arm:
        parser.error("--arm veya --driver gerekli")
    payload = run_one(args.arm, args.model, args.steps)
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
