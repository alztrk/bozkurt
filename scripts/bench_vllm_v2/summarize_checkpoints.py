"""Checkpoint'ler arasi benchmark ozeti ve regresyon isaretleme.

``runs/`` altindaki tum benchmark JSON'larini (v1 ve v2 semalari) toplar,
checkpoint bazinda en yeni kaydi secer, zaman icinde tablo uretir ve onceki
checkpoint'e gore dususleri isaretler.

Kullanim:
    python scripts/bench_vllm_v2/summarize_checkpoints.py --runs runs
    python scripts/bench_vllm_v2/summarize_checkpoints.py --runs runs \
        --threshold 2 --out runs/bench_summary.md --json runs/bench_summary.json

Esik: ``--threshold`` puan; bir checkpoint'in kaydinda tekrar kosusu gurultu
tabani varsa etkin esik ``max(threshold, gurultu)`` olur (vLLM sayisal
oynamasi regresyon sanilmasin).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CATEGORY_ORDER = [
    "language_modeling", "grammar", "knowledge", "math", "logic", "code",
    "generation", "context", "instruction_format",
]


def step_from_text(text: str) -> int | None:
    match = re.search(r"step[_-]?0*(\d+)", str(text), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def load_runs(root: Path, pattern: str = "bench*.json") -> list[dict]:
    """Benchmark JSON'larini tarar; okunamayan/ilgisiz dosyalari atlar."""
    records = []
    for path in sorted(Path(root).rglob(pattern)):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("categories"), dict):
            continue
        meta = data.get("meta") or {}
        total = None
        if isinstance(data.get("total"), dict):
            total = data["total"].get("raw")
        if total is None:
            total = data.get("total_score")
        if not isinstance(total, (int, float)):
            continue
        categories = {}
        for name, category in data["categories"].items():
            if isinstance(category, dict) and isinstance(category.get("score"), (int, float)):
                categories[name] = float(category["score"])
        stability = data.get("repeat_stability") or {}
        per_category_noise = {}
        for name, detail in (stability.get("per_category") or {}).items():
            if isinstance(detail, dict) and isinstance(detail.get("spread"), (int, float)):
                per_category_noise[name] = float(detail["spread"])
        checkpoint = meta.get("checkpoint")
        records.append({
            "path": str(path),
            "model": meta.get("model"),
            "checkpoint": checkpoint,
            "step": meta.get("step") or step_from_text(checkpoint or "") 
                    or step_from_text(str(path)),
            "generated_at": str(meta.get("generated_at") or ""),
            "total": float(total),
            "categories": categories,
            "schema": data.get("schema_version"),
            "noise_floor": stability.get("noise_floor"),
            "category_noise": per_category_noise,
            "timing_seconds": meta.get("timing_seconds"),
        })
    return records


def collapse_runs(records: list[dict]) -> list[dict]:
    """Ayni checkpoint'in tekrar kosularini tek satira indirir.

    Temsili kayit en yeni timestamp'li olandir; tekrar kosulari arasindaki
    fark ``repeat_spread`` alaninda saklanir.
    """
    groups: dict[tuple, list[dict]] = {}
    for record in records:
        if record["step"] is not None:
            key = (record["model"], record["step"])
        else:
            key = (record["model"], None, record["checkpoint"] or record["path"])
        groups.setdefault(key, []).append(record)
    rows = []
    for group in groups.values():
        group.sort(key=lambda r: (r["generated_at"], r["path"]))
        latest = dict(group[-1])
        spread = {}
        for name in latest["categories"]:
            values = [r["categories"][name] for r in group if name in r["categories"]]
            if len(values) >= 2:
                spread[name] = round(max(values) - min(values), 4)
        latest["repeat_spread"] = spread
        latest["runs_at_checkpoint"] = len(group)
        rows.append(latest)
    rows.sort(key=lambda r: (r["step"] is None, r["step"] or 0, r["generated_at"]))
    return rows


def _effective_threshold(row: dict, name: str, threshold: float) -> float:
    noise = max(float(row.get("noise_floor") or 0.0),
                float((row.get("category_noise") or {}).get(name, 0.0)),
                float((row.get("repeat_spread") or {}).get(name, 0.0)))
    return max(threshold, noise)


def find_regressions(rows: list[dict], threshold: float) -> list[dict]:
    """Ardisik checkpoint'ler arasinda esigi asan dususleri listeler."""
    regressions = []
    for previous, current in zip(rows, rows[1:]):
        for name in CATEGORY_ORDER:
            if name not in previous["categories"] or name not in current["categories"]:
                continue
            delta = current["categories"][name] - previous["categories"][name]
            effective = _effective_threshold(current, name, threshold)
            if delta < -effective:
                regressions.append({
                    "step": current["step"], "category": name,
                    "previous_step": previous["step"],
                    "previous": previous["categories"][name],
                    "current": current["categories"][name],
                    "delta": round(delta, 2), "threshold": round(effective, 2),
                })
        delta_total = current["total"] - previous["total"]
        effective = max(threshold, float(current.get("noise_floor") or 0.0))
        if delta_total < -effective:
            regressions.append({
                "step": current["step"], "category": "TOTAL",
                "previous_step": previous["step"],
                "previous": previous["total"], "current": current["total"],
                "delta": round(delta_total, 2), "threshold": round(effective, 2),
            })
    return regressions


def render_table(rows: list[dict], regressions: list[dict]) -> str:
    flagged = {(r["step"], r["category"]): r["delta"] for r in regressions}
    categories = [name for name in CATEGORY_ORDER
                  if any(name in row["categories"] for row in rows)]
    header = ["Adim", "Toplam", *categories, "Kosu"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---:"] * len(header)) + "|"]
    for row in rows:
        step = "-" if row["step"] is None else str(row["step"])
        cells = [step, f"{row['total']:.2f}"]
        for name in categories:
            value = row["categories"].get(name)
            if value is None:
                cells.append("-")
                continue
            delta = flagged.get((row["step"], name))
            cells.append(f"{value:.1f} ({delta:+.1f})" if delta is not None else f"{value:.1f}")
        total_delta = flagged.get((row["step"], "TOTAL"))
        if total_delta is not None:
            cells[1] = f"{row['total']:.2f} ({total_delta:+.1f})"
        cells.append(str(row.get("runs_at_checkpoint", 1)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_trend(rows: list[dict]) -> str:
    if len(rows) < 2:
        return "(en az iki checkpoint gerekli)"
    first, last = rows[0], rows[-1]
    lines = ["| Kategori | Ilk | Son | Fark | En iyi (adim) |", "|---|---:|---:|---:|---|"]
    for name in CATEGORY_ORDER:
        values = [(row["step"], row["categories"][name]) for row in rows
                  if name in row["categories"]]
        if len(values) < 2:
            continue
        best_step, best_value = max(values, key=lambda pair: pair[1])
        lines.append(f"| {name} | {values[0][1]:.1f} | {values[-1][1]:.1f} | "
                     f"{values[-1][1] - values[0][1]:+.1f} | {best_value:.1f} ({best_step}) |")
    lines.append(f"| TOTAL | {first['total']:.1f} | {last['total']:.1f} | "
                 f"{last['total'] - first['total']:+.1f} | - |")
    return "\n".join(lines)


def summarize(rows: list[dict], threshold: float) -> dict:
    regressions = find_regressions(rows, threshold)
    return {
        "checkpoints": [
            {key: row[key] for key in
             ("model", "step", "checkpoint", "generated_at", "total", "categories",
              "repeat_spread", "runs_at_checkpoint", "noise_floor", "schema", "path")}
            for row in rows
        ],
        "regressions": regressions,
        "trend_markdown": render_trend(rows),
        "table_markdown": render_table(rows, regressions),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--pattern", default="bench*.json")
    parser.add_argument("--threshold", type=float, default=2.0,
                        help="puan cinsinden regresyon esigi (gurultu tabani daha buyukse o kullanilir)")
    parser.add_argument("--out", type=Path, default=None, help="markdown ozet dosyasi")
    parser.add_argument("--json", type=Path, default=None, help="JSON ozet dosyasi")
    args = parser.parse_args(argv)

    records = load_runs(args.runs, args.pattern)
    if not records:
        print(f"Kayit bulunamadi: {args.runs}/{args.pattern}", flush=True)
        return 1
    rows = collapse_runs(records)
    summary = summarize(rows, args.threshold)
    markdown = "\n\n".join([
        "# Checkpoint benchmark ozeti",
        f"- Checkpoint sayisi: {len(rows)} (toplam {len(records)} kosu)",
        f"- Regresyon esigi: {args.threshold} puan (gurultu tabani varsa yukari cekilir)",
        "## Tablo",
        summary["table_markdown"],
        "## Trend",
        summary["trend_markdown"],
        "## Regresyonlar",
        ("Yok." if not summary["regressions"] else "\n".join(
            f"- adim {r['step']} `{r['category']}`: {r['previous']:.2f} -> "
            f"{r['current']:.2f} ({r['delta']:+.2f}, esik {r['threshold']})"
            for r in summary["regressions"])),
    ])
    print(markdown)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown + "\n", encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
