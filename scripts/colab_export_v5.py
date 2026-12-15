"""Colab A100: v5 final checkpoint'ten slim bf16 agirlik dosyasi cikarir."""

import json
from pathlib import Path

import torch

CKPT = Path("/content/checkpoints/bozkurt-150m-v5.pt")
OUT = Path("/content/bozkurt-150m-v5-bf16.pt")
METRICS = Path("/content/checkpoints/bozkurt-150m-v5.metrics.jsonl")


def main() -> int:
    payload = torch.load(CKPT, map_location="cpu", weights_only=True)
    slim = {
        "model": {k: v.to(torch.bfloat16) for k, v in payload["model"].items()},
        "config": payload["config"],
        "step": payload["step"],
        "tokens_processed": payload["tokens_processed"],
        "vocab_fingerprint": payload.get("vocab_fingerprint"),
    }
    torch.save(slim, OUT)
    print(f"slim yazildi: {OUT} ({OUT.stat().st_size/1e6:.0f} MB) step={slim['step']}", flush=True)
    validations = []
    for line in METRICS.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("event") == "validation":
            validations.append((rec["step"], rec["validation_loss"]))
    print(f"son validation: {validations[-1]}", flush=True)
    print(f"ilk validation: {validations[0]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
