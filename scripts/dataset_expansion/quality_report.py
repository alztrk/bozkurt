"""Staging koleksiyonlari icin kalite + kaynak raporu (manifest + BTID boyutu).

Kullanim:
  python scripts/dataset_expansion/quality_report.py <koleksiyon_dizini> [...]
Her dizinde manifest.csv (sentetik) veya ingest_meta.json + tokenized/ (dogal)
aranir; BTID token sayisi dosya boyutundan dogrulanir.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path


def btid_tokens(root: Path) -> int:
    return sum((p.stat().st_size - 20) // 2 for p in root.rglob("*.btok"))


def disk_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def report(root: Path) -> dict:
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
    ap = argparse.ArgumentParser(description="Staging kalite raporu")
    ap.add_argument("collections", nargs="+", type=Path)
    args = ap.parse_args()
    for c in args.collections:
        print(json.dumps(report(c), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
