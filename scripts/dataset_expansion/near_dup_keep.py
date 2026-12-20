"""Near-dup ciftlerinden egitim indeksi icin tutulacak kopyayi secer.

Her bagli bilesenden TEK dokuman korunur. Oncelik:
1. Benchmark dislamasi: bu satirlar dondurulur (ne birlesir ne cikarilir).
2. Kalite/lisans: dokuman duzeyinde meta veri YOK; bu yuzden exact-dedup
   ile ayni deterministik kural kullanilir: corpus sirasinda ilk gorulen
   (en kucuk global dokuman numarasi) korunur.
3. Ayni bileşendeki diger indeks satirlari cikarilir.

Cikti: cikarilan global dokuman numaralari (u32) + manifest.

Kullanim:
  python scripts/dataset_expansion/near_dup_keep.py
"""

from __future__ import annotations

import argparse
import json
from array import array
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read_triples(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<u4")
    if raw.size % 3:
        raise SystemExit(f"kayit uzunlugu 3'un kati degil: {path}")
    return raw.reshape(-1, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description="Near-dup tek kopya secimi")
    ap.add_argument("--pairs", type=Path, default=ROOT / "data" / "v7_index" / "near_dup_v7_pairs.bin")
    ap.add_argument("--index-dir", type=Path, default=ROOT / "data" / "v7_index" / "dedup_v7_train")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "v7_index" / "near_dup_removed.bin")
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data" / "v7_index" / "near_dup_keep_manifest.json")
    args = ap.parse_args()

    manifest = json.loads((args.index_dir / "index_manifest.json").read_text(encoding="utf-8"))
    idx = read_triples(args.index_dir / "index.bin")
    doc_ids = np.fromfile(args.index_dir / "doc_ids.bin", dtype="<u4")
    if doc_ids.size != idx.shape[0]:
        raise SystemExit("doc_ids.bin index.bin ile uyusmuyor")
    n = int(idx.shape[0])
    total_docs = int(manifest["total_documents"])
    lens = idx[:, 2].astype(np.uint64)

    # Benchmark satirlari: dondurulmus.
    bench = read_triples(args.index_dir / "benchmark_exclusions.bin")
    keys = (idx[:, 0].astype(np.uint64) << 32) | idx[:, 1].astype(np.uint64)
    bkeys = (bench[:, 0].astype(np.uint64) << 32) | bench[:, 1].astype(np.uint64)
    order = np.argsort(keys)
    pos = np.searchsorted(keys[order], bkeys)
    pos = np.clip(pos, 0, n - 1)
    bench_rows = order[pos][keys[order][pos] == bkeys]
    frozen = np.zeros(n, dtype=bool)
    frozen[bench_rows] = True

    # global dokuman numarasi -> indeks satiri
    rev = np.full(total_docs, -1, dtype=np.int32)
    rev[doc_ids] = np.arange(n, dtype=np.int32)

    raw = np.fromfile(args.pairs, dtype="<u8").reshape(-1, 2)
    a = rev[raw[:, 1]]
    b = rev[raw[:, 0] & 0xFFFFFFFF]
    mask = (a >= 0) & (b >= 0)
    a, b = a[mask], b[mask]
    mask = (~frozen[a]) & (~frozen[b])
    a, b = a[mask], b[mask]
    del raw, mask

    parent = array("i", range(n))

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for x, y in zip(a.tolist(), b.tolist()):
        rx, ry = find(x), find(y)
        if rx != ry:
            # kucuk kok temsilci olsun (deterministik)
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    roots = np.array([find(i) for i in range(n)], dtype=np.int32)
    # Bilesen basina en kucuk global dokuman numarasini koru (corpus sirasi).
    order = np.argsort(doc_ids, kind="stable")
    _, first = np.unique(roots[order], return_index=True)
    kept_mask = np.zeros(n, dtype=bool)
    kept_mask[order[first]] = True
    removed = np.nonzero(~frozen & ~kept_mask)[0].astype(np.uint32)
    removed_tokens = int(lens[removed].sum(dtype=np.uint64)) if removed.size else 0
    np.array([doc_ids[i] for i in removed], dtype=np.uint32).tofile(args.out)

    summary = {
        "schema": "bozkurt.near_dup_keep/1",
        "pairs_used": int(a.size),
        "index_documents": n,
        "frozen_benchmark_rows": int(frozen.sum()),
        "components_with_index_docs": int(first.size),
        "removed_documents": int(removed.size),
        "removed_tokens": removed_tokens,
        "keep_rule": "bilesen basina corpus sirasinda ilk dokuman; dokuman duzeyinde kalite/lisans meta verisi yok",
        "note": "Benchmark satirlari donduruldu; near-dup cikarma onlara uygulanmadi (kategoriler ayrik).",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
