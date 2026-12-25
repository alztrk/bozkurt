"""Kayıp eğrisi grafikleri: metrik JSONL dosyalarından tekrar kullanılabilir üretici.

Kullanım:
    python scripts/plot_curves.py \\
        --run "v4 (50M)=checkpoints/bozkurt-50m-v4.metrics.jsonl" \\
        --out archive/docs/figs/v5-loss-curve.png --title "v5 (150M) eğitim kayıp eğrisi"

    python scripts/plot_curves.py --validation-only \\
        --run "v3=checkpoints/bozkurt-50m-v3.metrics.jsonl" \\
        --run "v4=checkpoints/bozkurt-50m-v4.metrics.jsonl" \\
        --out archive/docs/figs/all-runs-validation.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(path: Path) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    train: list[tuple[int, float]] = []
    val: list[tuple[int, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("event") == "train":
            train.append((int(rec["step"]), float(rec["loss"])))
        elif rec.get("event") == "validation":
            val.append((int(rec["step"]), float(rec["validation_loss"])))
    return train, val


def smooth(values: list[float], window: int) -> list[float]:
    out = []
    total = 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Kayıp eğrisi grafiği üretimi.")
    parser.add_argument("--run", action="append", required=True,
                        help="'Etiket=yol' biçiminde, tekrarlanabilir")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", default=None)
    parser.add_argument("--smooth", type=int, default=25)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for index, spec in enumerate(args.run):
        label, _, raw_path = spec.partition("=")
        train, val = load_metrics(Path(raw_path))
        color = f"C{index}"
        if not args.validation_only and train:
            ax.plot([x for x, _ in train], [y for _, y in train],
                    alpha=0.22, lw=0.7, color=color)
            ax.plot([x for x, _ in train], smooth([y for _, y in train], args.smooth),
                    lw=2, color=color, label=f"{label} (train)")
        if val:
            ax.plot([x for x, _ in val], [y for _, y in val], "o-", color=color,
                    lw=2, ms=4, label=f"{label} (validation)" if not args.validation_only else label)
        print(f"{label}: train {len(train)} nokta, validation {len(val)} nokta"
              + (f", son val={val[-1]}" if val else ""))
    ax.set_xlabel("adım")
    ax.set_ylabel("kayıp (nat)")
    ax.grid(alpha=0.3)
    ax.legend()
    if args.title:
        ax.set_title(args.title)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"yazildi: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
