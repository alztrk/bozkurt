"""Holdout'u dil/kategori gruplarina bolerek checkpoint degerlendirir.

Kullanim:
    python scripts/eval_categories.py checkpoints/bozkurt-50m-bf16.pt \
        --data data/subsets/holdout --seq 2048 --batches 8 --batch-size 4
"""

import argparse
import math
from pathlib import Path

import torch

from bozkurt.dataset import TokenBatcher, load_shards
from bozkurt.evaluate import load_model
from bozkurt.train import chunked_cross_entropy


def main() -> int:
    parser = argparse.ArgumentParser(description="Dil/kategori bazli holdout eval.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/subsets/holdout"))
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    shards = load_shards(args.data)
    if not shards:
        raise SystemExit(f"veri yok: {args.data}")
    groups: dict[tuple[str, str], list] = {}
    for shard in shards:
        relative = shard.path.relative_to(args.data)
        lang = relative.parts[0] if len(relative.parts) >= 2 else "und"
        cat = relative.parts[1] if len(relative.parts) >= 3 else "general"
        groups.setdefault((lang, cat), []).append(shard)

    model, _payload = load_model(args.checkpoint, device)
    from dataclasses import replace

    if args.seq != model.config.max_seq_len:
        from bozkurt.model.transformer import CausalTransformer

        alt = CausalTransformer(replace(model.config, max_seq_len=args.seq)).to(device)
        alt.load_state_dict(model.state_dict())
        alt.eval()
        model = alt

    print(f"{'grup':>16} {'loss':>8} {'ppl':>9} {'pencere':>8}")
    for (lang, cat), group_shards in sorted(groups.items()):
        try:
            batcher = TokenBatcher(group_shards, args.seq, args.batch_size,
                                   mode="document", seed=2026 + args.seq)
        except ValueError as exc:
            print(f"{lang+'/'+cat:>16} ATLANDI ({exc})")
            continue
        total = torch.zeros((), device=device)
        with torch.no_grad():
            for _ in range(args.batches):
                inputs, targets = batcher.next_batch()
                inputs, targets = inputs.to(device), targets.to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = chunked_cross_entropy(model(inputs), targets)
                total = total + loss.detach()
        avg = float(total.item()) / args.batches
        print(f"{lang+'/'+cat:>16} {avg:8.4f} {math.exp(avg):9.2f} {args.batches*args.batch_size:8d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
