"""Orijinal Bozkurt modeli ile HF/vLLM model dizininin sayisal esdegerligini dogrular.

Ayni agirliklar, ayni token dizisi: logitler karsilastirilir. Fark yalnizca
kayan nokta yuvarlamasi duzeyinde olmali (max|fark| < tolerans).

Kullanim (WSL vLLM venv, repo kokunde):
    PYTHONPATH=src python scripts/bench_vllm/verify_equivalence.py \
        --checkpoint C:/.../50m_pretrain-step061035.pt \
        --hf-dir checkpoints/bench_vllm/bozkurt-50m-hf
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.config import ModelConfig  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**payload["config"])
    original = CausalTransformer(config)
    original.load_state_dict(payload["model"])
    original.eval()

    hf = AutoModelForCausalLM.from_pretrained(
        args.hf_dir, trust_remote_code=True, dtype=torch.float32
    ).eval()
    same_embedding = torch.equal(
        hf.model.embed_tokens.weight, original.token_embedding.weight
    )
    print("gomme agirligi birebir ayni:", same_embedding)

    generator = torch.Generator().manual_seed(args.seed)
    ids = torch.randint(260, config.vocab_size, (2, 37), generator=generator)
    ids[:, 0] = 256  # BOS
    with torch.no_grad():
        logits_original = original(ids)
        logits_hf = hf(input_ids=ids, use_cache=False).logits
    diff = (logits_original - logits_hf).abs()
    print(f"sekli: {tuple(logits_original.shape)}")
    print(f"max|fark|: {diff.max().item():.3e}  ort: {diff.mean().item():.3e}")
    print(f"korelasyon: {torch.corrcoef(torch.stack([logits_original.flatten(), logits_hf.flatten()]))[0,1].item():.8f}")
    ok = diff.max().item() < args.tolerance
    print("SONUC:", "ESDEGER" if ok else "FARKLI")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
