"""Metrik JSONL'den kayip egrisi sekli uretir (validation + 250-adim train ortalamasi)."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Loss egrisi PNG uretimi.")
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", default="")
    args = parser.parse_args()

    buckets: dict[int, list[float]] = defaultdict(list)
    validations = []
    for line in args.metrics.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("event") == "train":
            buckets[rec["step"] // 250].append(rec["loss"])
        elif rec.get("event") == "validation":
            validations.append((rec["step"], rec["validation_loss"]))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    xs = sorted(buckets)
    ax.plot([x * 250 + 125 for x in xs],
            [sum(buckets[x]) / len(buckets[x]) for x in xs],
            ".", ms=4, label="Egitim kaybı (250-adım ort.)")
    ax.plot([s for s, _ in validations], [v for _, v in validations],
            "-", lw=1.5, marker="o", ms=3, label="Validation kaybı")
    ax.set_xlabel("Adım")
    ax.set_ylabel("Kayıp")
    if args.title:
        ax.set_title(args.title)
    ax.legend()
    ax.grid(alpha=0.3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output)
    print(f"yazildi: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
