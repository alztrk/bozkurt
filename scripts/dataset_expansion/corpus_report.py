"""Corpus raporlari: BTID token ozeti ve staging koleksiyon kalitesi.

Kullanim:
  python scripts/dataset_expansion/corpus_report.py tokenized <btok_dizini> [...]
  python scripts/dataset_expansion/corpus_report.py collections <koleksiyon_dizini> [...]

`tokenized`: (dil,kategori) bazinda token sayilari (BTID dosya boyutundan).
`collections`: manifest.csv varsa sentetik ozet, yoksa ingest_meta.json +
tokenized/eval BTID toplamlari.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from collections import Counter
from pathlib import Path


def audit(root: Path) -> Counter:
    """BTID agacindaki (dil,kategori) token sayilari."""
    totals: Counter = Counter()
    for p in sorted(root.rglob("*.btok")):
        rel = p.relative_to(root)
        lang = rel.parts[0] if len(rel.parts) >= 3 else "und"
        cat = rel.parts[1] if len(rel.parts) >= 3 else "general"
        toks = (p.stat().st_size - 20) // 2
        totals[(lang, cat)] += toks
        totals[(lang, "ALL")] += toks
        totals[("ALL", "ALL")] += toks
    return totals


def btid_tokens(root: Path) -> int:
    return sum((p.stat().st_size - 20) // 2 for p in root.rglob("*.btok"))


def disk_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def collection_report(root: Path) -> dict:
    out = {"collection": str(root), "disk_bytes": disk_bytes(root)}
    man = root / "manifest.csv"
    if man.exists():
        rows = list(csv.DictReader(open(man, encoding="utf-8")))
        train = [r for r in rows if r["split"] == "train"]
        out.update({
            "kind": "sentetik-programatik",
            "docs_train": len(train), "docs_eval": len(rows) - len(train),
            "unique_hashes": len({r["doc_hash"] for r in rows}),
            "tokens_train_manifest": sum(int(r["tokens"]) for r in train),
            "tokens_train_btid": btid_tokens(root / "tokenized") if (root / "tokenized").exists() else None,
            "by_lang": dict(collections.Counter(r["lang"] for r in train)),
            "by_category": dict(collections.Counter(r["category"] for r in train)),
            "by_difficulty": dict(sorted(collections.Counter(r["difficulty"] for r in train).items())),
            "by_fmt": dict(collections.Counter(r["fmt"] for r in train)),
            "families": len({(r["category"], r["subcategory"]) for r in train}),
            "subcategories": sorted({f"{r['category']}/{r['subcategory']}" for r in train}),
        })
    else:
        meta_p = root / "ingest_meta.json"
        out.update({
            "kind": "dogal-ingest",
            "tokens_train_btid": btid_tokens(root / "tokenized") if (root / "tokenized").exists() else 0,
            "tokens_eval_btid": btid_tokens(root / "eval") if (root / "eval").exists() else 0,
            "ingest_stats": json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {},
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Corpus raporlari")
    sub = ap.add_subparsers(dest="command", required=True)
    p1 = sub.add_parser("tokenized", help="BTID token ozeti")
    p1.add_argument("directories", nargs="+", type=Path)
    p2 = sub.add_parser("collections", help="staging koleksiyon kalitesi")
    p2.add_argument("directories", nargs="+", type=Path)
    args = ap.parse_args()

    if args.command == "tokenized":
        for root in args.directories:
            print(f"## {root}")
            totals = audit(root)
            for (lang, cat) in sorted(totals):
                print(f"| {lang} | {cat} | {totals[(lang, cat)]:,} | {totals[(lang, cat)] / 1e9:.3f}B |")
    else:
        for c in args.directories:
            print(json.dumps(collection_report(c), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
