"""Colab checkpoint'inden slim bf16 agirlik dosyasi cikarir (v1-v5 tek betik).

Eski kopya betiklerin (colab_export_checkpoint, colab_export_v3..v5) yerini alir.
Not: vLLM / safetensors ihracati icin ``scripts/colab_train/export_inference.py``
kullanilmalidir.

Kullanim:
    python scripts/colab/export_slim.py --run v5
    python scripts/colab/export_slim.py --checkpoint ckpt.pt --out slim.pt --metrics run.metrics.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

RUN_PRESETS: dict[str, dict[str, str]] = {
    "v1": {
        "ckpt": "/content/checkpoints/bozkurt-50m.pt",
        "out": "/content/bozkurt-50m-bf16.pt",
        "metrics": "/content/checkpoints/bozkurt-50m.metrics.jsonl",
    },
    "v2": {
        "ckpt": "/content/checkpoints/bozkurt-50m-v2.pt",
        "out": "/content/bozkurt-50m-v2-bf16.pt",
        "metrics": "/content/checkpoints/bozkurt-50m-v2.metrics.jsonl",
    },
    "v3": {
        "ckpt": "/content/checkpoints/bozkurt-50m-v3.pt",
        "out": "/content/bozkurt-50m-v3-bf16.pt",
        "metrics": "/content/checkpoints/bozkurt-50m-v3.metrics.jsonl",
    },
    "v4": {
        "ckpt": "/content/checkpoints/bozkurt-50m-v4.pt",
        "out": "/content/bozkurt-50m-v4-bf16.pt",
        "metrics": "/content/checkpoints/bozkurt-50m-v4.metrics.jsonl",
    },
    "v5": {
        "ckpt": "/content/checkpoints/bozkurt-150m-v5.pt",
        "out": "/content/bozkurt-150m-v5-bf16.pt",
        "metrics": "/content/checkpoints/bozkurt-150m-v5.metrics.jsonl",
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", choices=sorted(RUN_PRESETS), default="v5")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    preset = RUN_PRESETS[args.run]
    ckpt_path = args.checkpoint or Path(preset["ckpt"])
    out_path = args.out or Path(preset["out"])
    metrics_path = args.metrics or Path(preset["metrics"])

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    slim = {
        "model": {k: v.to(torch.bfloat16) for k, v in payload["model"].items()},
        "config": payload["config"],
        "step": payload["step"],
        "tokens_processed": payload["tokens_processed"],
        "vocab_fingerprint": payload.get("vocab_fingerprint"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, out_path)
    print(
        f"slim yazildi: {out_path} ({out_path.stat().st_size / 1e6:.0f} MB) step={slim['step']}",
        flush=True,
    )

    if metrics_path.exists():
        validations: list[tuple[int, float]] = []
        losses: list[float] = []
        for line in metrics_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("event") == "validation":
                validations.append((rec["step"], rec["validation_loss"]))
            elif rec.get("event") == "train" and "loss" in rec:
                losses.append(float(rec["loss"]))
        if validations:
            print(f"ilk validation: {validations[0]}", flush=True)
            print(f"son validation: {validations[-1]}", flush=True)
        if len(losses) >= 5:
            print(f"son 5 train loss ort: {sum(losses[-5:]) / 5:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
