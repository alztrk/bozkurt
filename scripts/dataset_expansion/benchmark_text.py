"""Benchmark parquet dosyalarini ortak metin formatina cevirir.

Cikti: data/benchmarks/_text/<benchmark>.bin - uzunluk-onekli kayitlar
([u32 LE][UTF-8 metin]); her kayit bir ornegin tum metin alanlarinin
birlestirilmesidir. Rust kontaminasyon tarayicisi bu bicimi okur.

Kullanim:
  python scripts/dataset_expansion/benchmark_text.py [--root data/benchmarks]
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import pyarrow.parquet as pq

SKIP = {"_license_unclear", "_tools", "_text", "_corpus"}


def row_text(row: dict) -> str:
    parts = []
    for value in row.values():
        if isinstance(value, str) and value.strip():
            parts.append(value)
        elif isinstance(value, (list, tuple)):
            parts.extend(str(v) for v in value if str(v).strip())
        elif isinstance(value, dict):
            parts.extend(str(v) for v in value.values() if str(v).strip())
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/benchmarks"))
    args = ap.parse_args()
    out_dir = args.root / "_text"
    out_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    for bench in sorted(p for p in args.root.iterdir() if p.is_dir() and p.name not in SKIP):
        parquets = sorted(bench.glob("*.parquet"))
        if not parquets:
            continue
        records = []
        for pq_path in parquets:
            table = pq.read_table(pq_path)
            for row in table.to_pylist():
                text = row_text(row)
                if text.strip():
                    records.append(text)
        target = out_dir / f"{bench.name}.bin"
        tmp = target.with_suffix(".bin.tmp")
        with open(tmp, "wb") as fh:
            for text in records:
                data = text.encode("utf-8")
                fh.write(struct.pack("<I", len(data)))
                fh.write(data)
        tmp.replace(target)
        index[bench.name] = {"records": len(records),
                             "bytes": target.stat().st_size,
                             "files": [p.name for p in parquets]}
        print(f"{bench.name:20s} {len(records):>7,} kayit  {target.stat().st_size/1e6:7.2f} MB")
    (out_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"toplam benchmark: {len(index)} | {sum(v['records'] for v in index.values()):,} kayit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
