"""Checkpoint degerlendirme: sabit dokuman pencerelerinde loss/PPL/dogruluk."""

import argparse
import math
import time
from dataclasses import replace
from pathlib import Path

import torch

from bozkurt.config import ModelConfig
from bozkurt.dataset import TokenBatcher, load_shards, split_train_validation
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import chunked_cross_entropy


def load_model(checkpoint: Path, device: torch.device) -> tuple[CausalTransformer, dict]:
    # CPU'da oku: optimizer durumlari GPU bellekte yer kaplamasin (1B'de ~8 GiB).
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload.pop("optimizer", None)
    config = ModelConfig(**payload["config"])
    model = CausalTransformer(config).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, payload


def evaluate_checkpoint(
    checkpoint: Path,
    data_dir: Path,
    sequence_lengths: list[int],
    batches: int = 32,
    batch_size: int = 8,
    seed: int = 2026,
    device_name: str = "cuda" if torch.cuda.is_available() else "cpu",
    precision: str = "bf16",
    split_validation: bool = True,
) -> list[dict]:
    device = torch.device(device_name)
    shards = load_shards(data_dir)
    if not shards:
        raise ValueError(f"veri dizininde .btok yok: {data_dir}")
    if split_validation:
        _, validation_shards = split_train_validation(shards)
        if not validation_shards:
            validation_shards = [shards[-1]]
    else:
        # Verilen dizin zaten holdout: yeniden bolme (her 20'de 1) yapma.
        validation_shards = shards

    base_model, payload = load_model(checkpoint, device)
    base_config = base_model.config
    expected_fp = payload.get("vocab_fingerprint")
    if expected_fp is not None and any(
        shard.fingerprint != expected_fp for shard in validation_shards
    ):
        raise ValueError("checkpoint sozluk parmak izi veri ile uyusmuyor")

    results: list[dict] = []
    for seq_len in sequence_lengths:
        if seq_len == base_config.max_seq_len:
            model = base_model
        else:
            config = replace(base_config, max_seq_len=seq_len)
            model = CausalTransformer(config).to(device)
            model.load_state_dict(base_model.state_dict())
            model.eval()
        batcher = TokenBatcher(
            validation_shards, seq_len, batch_size, mode="document", seed=seed + seq_len
        )
        total_loss = 0.0
        correct = 0
        total_tokens = 0
        start = time.time()
        with torch.no_grad():
            for _ in range(batches):
                inputs, targets = batcher.next_batch()
                inputs, targets = inputs.to(device), targets.to(device)
                ctx = (
                    torch.autocast(device.type, dtype=torch.bfloat16)
                    if precision == "bf16"
                    else torch.autocast(device.type, enabled=False)
                )
                with ctx:
                    logits = model(inputs)
                    loss = chunked_cross_entropy(logits, targets)
                total_loss += float(loss.item())
                predicted = logits.float().argmax(dim=-1)
                correct += int((predicted == targets).sum().item())
                total_tokens += targets.numel()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = max(time.time() - start, 1e-9)
        avg_loss = total_loss / batches
        results.append(
            {
                "sequence_length": seq_len,
                "loss": avg_loss,
                "perplexity": math.exp(avg_loss),
                "token_accuracy": correct / total_tokens,
                "tokens_per_second": total_tokens / elapsed,
                "tokens_evaluated": total_tokens,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Checkpoint degerlendirme.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/tokenized"))
    parser.add_argument("--sequence-lengths", type=int, nargs="+")
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--holdout", action="store_true", help="veri dizini zaten holdout: yeniden bolme yapma")
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    lengths = args.sequence_lengths or [payload["config"]["max_seq_len"]]
    results = evaluate_checkpoint(
        args.checkpoint, args.data, lengths,
        batches=args.batches, batch_size=args.batch_size, seed=args.seed,
        device_name=args.device, precision=args.precision,
        split_validation=not args.holdout,
    )
    for row in results:
        print(
            f"seq={row['sequence_length']} loss={row['loss']:.4f} "
            f"ppl={row['perplexity']:.2f} acc={row['token_accuracy']:.2%}"
        )


if __name__ == "__main__":
    main()
