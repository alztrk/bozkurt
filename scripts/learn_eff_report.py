"""learn_eff_pilot.py sonuclarini ozetler: markdown tablo + esit-duvar tahmini.

Kullanim:
  python scripts/learn_eff_report.py checkpoints/learn_eff/optimizer_screen.jsonl
  python scripts/learn_eff_report.py results.jsonl --sort bpb --json-out summary.json

Esit duvar-saati sutunu bir *tahmin*dir: en hizli kosunun duvar suresinde
digerlerinin isleyebilecegi token sayisi (olculen tok/sn ile) kadar token
noktasinda kayip egrisi dogrusal ara degerlenir. Gercek bir kosu degildir.
"""

import argparse
import json
import math
import sys
from pathlib import Path


def load_rows(paths: list[Path]) -> list[dict]:
    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("event") == "run":
                rows.append(row)
    return rows


def group_by_name(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row.get("name", "?"), []).append(row)
    return groups


def mean_std(values: list[float]) -> tuple[float, float]:
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return float("nan"), float("nan")
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(var)


def interpolate_loss(curve: list[float], tokens: int, steps: int,
                     n_points: int) -> float | None:
    """Kayip egrisinden (esit aralikli ornek) token noktasinda tahmin."""
    if not curve:
        return None
    stride = max(1, steps // 40)
    xs = [(i + 1) * stride for i in range(len(curve))]
    if tokens <= xs[0]:
        return curve[0]
    if tokens >= xs[-1]:
        return curve[-1]
    for i in range(1, len(xs)):
        if tokens <= xs[i]:
            frac = (tokens - xs[i - 1]) / max(1, xs[i] - xs[i - 1])
            return curve[i - 1] + frac * (curve[i] - curve[i - 1])
    return curve[-1]


def tokens_to_target(row: dict, target: float) -> int | None:
    """Val eğrisinde hedef kayba ilk ulaşılan token (yoksa None)."""
    for point in row.get("val_curve", []):
        if point.get("val_loss") is not None and point["val_loss"] <= target:
            return int(point["tokens"])
    return None


def summarize(groups: dict[str, list[dict]], target: float | None = None,
              peak_tflops: float | None = None) -> list[dict]:
    fastest = None
    for rows in groups.values():
        for row in rows:
            if "wall_seconds" not in row:
                continue
            if fastest is None or row["wall_seconds"] < fastest:
                fastest = row["wall_seconds"]
    out = []
    for name, rows in groups.items():
        ok = [r for r in rows if "error" not in r]
        if not ok:
            out.append({"name": name, "errors": len(rows)})
            continue
        val, val_std = mean_std([r["val_loss"] for r in ok])
        bpb, bpb_std = mean_std([r["val_bpb"] for r in ok])
        tr, _ = mean_std([r["tr_bpb"] for r in ok])
        en, _ = mean_std([r["en_bpb"] for r in ok])
        tps, _ = mean_std([r["tokens_per_second"] for r in ok])
        wall, _ = mean_std([r["wall_seconds"] for r in ok])
        vram, _ = mean_std([r["peak_vram_gib"] for r in ok])
        gnorm, _ = mean_std([r["grad_norm_mean"] for r in ok if r["grad_norm_mean"]])
        # MFU: yalniz model FLOP'u (optimizer ek hesabi haric) / egitim suresi.
        tflops, _ = mean_std([
            r.get("flops_per_step", 0.0) * r.get("steps", 1)
            / max(r.get("train_seconds", 1e-9), 1e-9) / 1e12 for r in ok])
        mfu = (tflops / peak_tflops * 100.0
               if peak_tflops else None)
        spikes = sum(r.get("loss_spikes", 0) + r.get("grad_spikes", 0) for r in ok)
        nonfinite = sum(r.get("nonfinite", 0) for r in ok)
        eq_wall = None
        if fastest is not None and len(ok) == 1:
            row = ok[0]
            target_tokens = int(row["tokens"] * fastest / max(row["wall_seconds"], 1e-9))
            eq_wall = interpolate_loss(row.get("loss_curve", []), target_tokens,
                                       row.get("steps", 1), 40)
        to_target = None
        if target is not None:
            hits = [tokens_to_target(r, target) for r in ok]
            hits = [h for h in hits if h is not None]
            to_target = min(hits) if hits else None
        out.append({
            "name": name, "seeds": len(ok), "val_loss": val, "val_std": val_std,
            "tokens_to_target": to_target,
            "bpb": bpb, "bpb_std": bpb_std, "tr_bpb": tr, "en_bpb": en,
            "tokens_per_second": tps, "wall_seconds": wall,
            "model_tflops": tflops, "mfu": mfu,
            "peak_vram_gib": vram, "grad_norm_mean": gnorm,
            "stability_events": spikes, "nonfinite": nonfinite,
            "loss_at_equal_wall": eq_wall,
        })
    out.sort(key=lambda r: (r.get("val_loss") is None, r.get("val_loss", float("inf"))))
    return out


def to_markdown(summary: list[dict]) -> str:
    lines = [
        "| ad | seed | val loss | BPB | TR BPB | EN BPB | tok/s | duvar s | VRAM GiB | gnorm | olay |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        if "val_loss" not in row:
            lines.append(f"| {row['name']} | - | HATA ({row['errors']}) | - | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {row['name']} | {row['seeds']} | {row['val_loss']:.4f} "
            f"+- {row['val_std']:.4f} | {row['bpb']:.4f} | {row['tr_bpb']:.4f} | "
            f"{row['en_bpb']:.4f} | {row['tokens_per_second']:.0f} | "
            f"{row['wall_seconds']:.1f} | {row['peak_vram_gib']:.2f} | "
            f"{row['grad_norm_mean']:.3f} | {row['stability_events']} |"
        )
    if any(row.get("mfu") is not None for row in summary):
        lines += ["", "| ad | model TFLOP/s | MFU % |", "|---|---:|---:|"]
        for row in summary:
            if row.get("mfu") is not None:
                lines.append(f"| {row['name']} | {row['model_tflops']:.2f} | "
                             f"{row['mfu']:.1f} |")
    if any(row.get("tokens_to_target") is not None for row in summary):
        lines += ["", "| ad | hedefe ulaşan token |", "|---|---:|"]
        for row in summary:
            if row.get("tokens_to_target") is not None:
                lines.append(f"| {row['name']} | {row['tokens_to_target']:,} |")
    return "\n".join(lines)


def main() -> int:
    # Windows konsolu cp1252 olabilir; Turkce karakterler icin UTF-8'e gec.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Ogrenme verimliligi sonuc ozeti")
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--sort", choices=("loss", "bpb", "speed"), default="loss")
    parser.add_argument("--target", type=float, default=None,
                        help="hedef val loss: ilk ulaşma tokenini de raporla")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--peak-tflops", type=float, default=None,
                        help="teorik tepe TFLOPS: MFU sutunu eklenir")
    args = parser.parse_args()
    rows = load_rows(args.results)
    summary = summarize(group_by_name(rows), target=args.target,
                        peak_tflops=args.peak_tflops)
    if args.sort == "bpb":
        summary.sort(key=lambda r: r.get("bpb", float("inf")))
    elif args.sort == "speed":
        summary.sort(key=lambda r: -r.get("tokens_per_second", 0))
    print(to_markdown(summary))
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
