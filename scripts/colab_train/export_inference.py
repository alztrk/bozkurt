"""Final checkpoint'ten temiz inference checkpoint'i uretir.

Checkpoint'ler Schedule-Free *eval (x)* agirliklariyla kaydedilir; bu script
optimizer/RNG durumunu atip yalniz model agirliklarini safetensors olarak yazar.

Kullanim:
    python scripts/colab_train/export_inference.py checkpoints/50m_pretrain.pt \
        --out checkpoints/50m_inference.safetensors
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> int:
    parser = argparse.ArgumentParser(description="Inference checkpoint uret.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights = payload["model"]
    config = payload.get("config") or {}
    step = payload.get("step")
    tokens = payload.get("tokens_processed")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {key: value.contiguous() for key, value in weights.items()},
        str(args.out),
        metadata={
            "config": json.dumps(config),
            "step": str(step),
            "tokens_processed": str(tokens),
            "vocab_fingerprint": str(payload.get("vocab_fingerprint")),
            "note": "Schedule-Free eval (x) agirliklari; optimizer state yok",
        },
    )
    print(f"yazildi: {args.out} ({len(weights)} tensör, adim {step}, "
          f"{tokens} token)")

    # hizli yukleme dogrulamasi
    from safetensors.torch import load_file
    loaded = load_file(str(args.out))
    same = all(torch.equal(loaded[key], weights[key]) for key in weights)
    print("yukleme dogrulamasi:", "OK" if same else "FARKLI")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
