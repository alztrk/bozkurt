"""Colab A100: son checkpoint'i validation + ornek uretimle test eder."""

import sys
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import torch

from bozkurt.evaluate import evaluate_checkpoint, load_model
from bozkurt.sample import generate_sample

CKPT = Path("/content/checkpoints/bozkurt-50m.pt")
DATA = Path("/content/data50m")
VOCAB = Path("/content/tokenizer_16k_v2.vocab")


def main() -> int:
    payload = torch.load(CKPT, map_location="cpu", weights_only=True)
    print(f"checkpoint step={payload.get('step')} tokens={payload.get('tokens_processed')}", flush=True)
    del payload
    results = evaluate_checkpoint(
        CKPT, DATA, [2048], batches=12, batch_size=16, seed=2026,
    )
    for row in results:
        print("EVAL", row, flush=True)
    for prompt, temp, top_k in [
        ("Türkiye'nin başkenti", 0.0, None),
        ("The history of the Roman Empire", 0.0, None),
        ("Türkiye'de hava durumu", 0.7, 40),
    ]:
        text = generate_sample(
            CKPT, VOCAB, prompt, max_new_tokens=48,
            temperature=temp, top_k=top_k, seed=7,
        )
        print(f"--- [{prompt}] temp={temp} ---", flush=True)
        print(text[:600].replace("\n", " "), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
