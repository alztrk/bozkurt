"""Orijinal Bozkurt modeli ile HF/vLLM model dizininin sayisal esdegerligini dogrular.

Ayni agirliklar, ayni token dizisi: logitler ve token basina NLL karsilastirilir.
Fark yalnizca kayan nokta yuvarlamasi duzeyinde olmali (max|fark| < tolerans).

Varsayilan aygit CPU'dur: bu kontrol GPU'ya dokunmadan yapilabilir. GPU'da
kosmak icin acikca ``--device cuda`` verilmelidir (tek GPU kuralina dikkat).

Kullanim (repo kokunde, torch'lu herhangi bir venv):
    PYTHONPATH=src python scripts/bench_vllm_v2/verify_equivalence.py \
        --checkpoint C:/.../50m_pretrain-step061035.pt \
        --hf-dir checkpoints/bench_vllm_v2/bozkurt-50m-hf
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
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--length", type=int, default=37)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ModelConfig(**payload["config"])
    original = CausalTransformer(config)
    original.load_state_dict(payload["model"])
    original.eval().to(device)

    hf = AutoModelForCausalLM.from_pretrained(
        args.hf_dir, trust_remote_code=True, dtype=torch.float32
    ).eval().to(device)
    same_embedding = torch.equal(
        hf.model.embed_tokens.weight.cpu(), original.token_embedding.weight.cpu()
    )
    print("gomme agirligi birebir ayni:", same_embedding)

    generator = torch.Generator().manual_seed(args.seed)
    ids = torch.randint(260, config.vocab_size, (args.batch, args.length), generator=generator)
    ids[:, 0] = 256  # BOS
    ids = ids.to(device)
    with torch.no_grad():
        logits_original = original(ids)
        logits_hf = hf(input_ids=ids, use_cache=False).logits
    diff = (logits_original - logits_hf).abs()
    print(f"sekli: {tuple(logits_original.shape)}")
    print(f"max|fark|: {diff.max().item():.3e}  ort: {diff.mean().item():.3e}")
    correlation = torch.corrcoef(
        torch.stack([logits_original.flatten(), logits_hf.flatten()])
    )[0, 1].item()
    print(f"korelasyon: {correlation:.8f}")

    # Token basina NLL: orijinal ile HF ayni tokenlara ne kadar benzer olasilik veriyor?
    nll_original = torch.nn.functional.cross_entropy(
        logits_original[:, :-1].reshape(-1, config.vocab_size).float(),
        ids[:, 1:].reshape(-1), reduction="none").reshape(args.batch, args.length - 1)
    nll_hf = torch.nn.functional.cross_entropy(
        logits_hf[:, :-1].reshape(-1, config.vocab_size).float(),
        ids[:, 1:].reshape(-1), reduction="none").reshape(args.batch, args.length - 1)
    nll_diff = (nll_original - nll_hf).abs()
    print(f"NLL max|fark|: {nll_diff.max().item():.3e}  "
          f"ort: {nll_diff.mean().item():.3e}")

    ok = diff.max().item() < args.tolerance and same_embedding
    print("SONUC:", "ESDEGER" if ok else "FARKLI")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
