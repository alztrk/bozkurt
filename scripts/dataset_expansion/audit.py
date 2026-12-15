"""Tokenize edilmis corpus denetimi: (dil,kategori) token sayilari (BTID boyutundan).

Kullanim:
  python scripts/dataset_expansion/audit.py --tokenized data/tokenized [--extra <dir> ...]
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path


def audit(root: Path) -> Counter:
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


def main() -> int:
    ap = argparse.ArgumentParser(description="BTID corpus denetimi")
    ap.add_argument("--tokenized", type=Path, nargs="+", required=True)
    args = ap.parse_args()
    for root in args.tokenized:
        print(f"## {root}")
        totals = audit(root)
        for (lang, cat) in sorted(totals):
            print(f"| {lang} | {cat} | {totals[(lang, cat)]:,} | {totals[(lang, cat)] / 1e9:.3f}B |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
