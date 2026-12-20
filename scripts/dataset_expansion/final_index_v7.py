"""V7 ana-corpus nihai indeksi: exact-dedup + holdout + benchmark dislamasi.

Girdiler:
- data/v7_index/dedup_v7_train/index_manifest.json  (holdout onceden dislanmis)
- data/v7_index/dedup_v7_train/index.bin             (shard_id, start, len)
- data/v7_index/dedup_v7_train/benchmark_exclusions.bin (shard_id, start, len)
- data/subsets_v7/holdout_manifest.json              (holdout dokuman/token)
- data/v7_index/near_dup_v7.json                     (yalniz rapor; ciftler)

Kategoriler ayriktir: benchmark kaydi tekil train indeksinde yoksa
(holdout bandi veya exact kopya) tekrar dusulmez. Fiziksel kopya uretmez.

Kullanim:
  python scripts/dataset_expansion/final_index_v7.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read_triples(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<u4")
    if raw.size % 3:
        raise SystemExit(f"kayit uzunlugu 3'un kati degil: {path}")
    return raw.reshape(-1, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description="V7 ana-corpus nihai indeksi")
    ap.add_argument("--dedup-dir", type=Path, default=ROOT / "data" / "v7_index" / "dedup_v7_train")
    ap.add_argument("--holdout-manifest", type=Path,
                    default=ROOT / "data" / "subsets_v7" / "holdout_manifest.json")
    ap.add_argument("--near-dup", type=Path, default=ROOT / "data" / "v7_index" / "near_dup_v7.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "v7_index" / "final_index_v7_main.json")
    args = ap.parse_args()

    manifest = json.loads((args.dedup_dir / "index_manifest.json").read_text(encoding="utf-8"))
    holdout = json.loads(args.holdout_manifest.read_text(encoding="utf-8"))
    near = json.loads(args.near_dup.read_text(encoding="utf-8")) if args.near_dup.exists() else {}

    idx = read_triples(args.dedup_dir / "index.bin")
    if idx.shape[0] != int(manifest["documents"]):
        raise SystemExit("index.bin satir sayisi manifest ile uyusmuyor")
    # Tekil indeks token toplami: index.bin'deki len alanlarinin toplami.
    index_tokens = int(idx[:, 2].sum(dtype=np.uint64))

    bench = read_triples(args.dedup_dir / "benchmark_exclusions.bin")
    bench_tokens = int(bench[:, 2].sum(dtype=np.uint64))
    keys = (idx[:, 0].astype(np.uint64) << 32) | idx[:, 1].astype(np.uint64)
    bkeys = (bench[:, 0].astype(np.uint64) << 32) | bench[:, 1].astype(np.uint64)
    in_index = np.isin(bkeys, keys)
    bench_in_index = int(np.unique(bkeys[in_index]).size)
    # Ayni dokuman birden fazla benchmark'ta isaretli olabilir; token sayiminda
    # tekrarlari saymamak icin benzersiz satirlarin ilk kaydi kullanilir.
    matched = bkeys[in_index]
    _, first = np.unique(matched, return_index=True)
    bench_in_index_tokens = int(bench[in_index][first, 2].sum(dtype=np.uint64))

    # Dil/kategori kirilimi: shard yolu "<lang>/<kategori>/shard_...".
    shards = manifest["shards"]
    lc_names = []
    lc_code_of_shard = np.empty(len(shards), dtype=np.int64)
    for i, rel in enumerate(shards):
        parts = rel.split("/")
        lc = f"{parts[0]}/{parts[1]}" if len(parts) >= 3 else "und/general"
        if lc not in lc_names:
            lc_names.append(lc)
        lc_code_of_shard[i] = lc_names.index(lc)
    sid = idx[:, 0].astype(np.int64)
    doc_counts = np.bincount(lc_code_of_shard[sid], minlength=len(lc_names))
    token_sums = np.zeros(len(lc_names), dtype=np.uint64)
    np.add.at(token_sums, lc_code_of_shard[sid], idx[:, 2].astype(np.uint64))
    bench_idx = bench[in_index][first]
    bsid = bench_idx[:, 0].astype(np.int64)
    doc_counts = doc_counts - np.bincount(lc_code_of_shard[bsid], minlength=len(lc_names))
    for b_sid, b_len in zip(bsid, bench_idx[:, 2].astype(np.uint64)):
        token_sums[lc_code_of_shard[b_sid]] -= b_len
    near_keep_path = ROOT / "data" / "v7_index" / "near_dup_keep_manifest.json"
    near_keep = json.loads(near_keep_path.read_text(encoding="utf-8")) if near_keep_path.exists() else None
    near_removed_tokens = int(near_keep["removed_tokens"]) if near_keep else 0
    near_removed_docs = int(near_keep["removed_documents"]) if near_keep else 0
    by_lc = {n: int(token_sums[i]) for i, n in enumerate(lc_names)}
    docs_lc = {n: int(doc_counts[i]) for i, n in enumerate(lc_names)}
    if near_keep is not None:
        # Near-dup ile cikarilan satirlari da dil/kategori kirilimindan dus.
        doc_ids = np.fromfile(args.dedup_dir / "doc_ids.bin", dtype="<u4")
        rev = np.full(int(manifest["total_documents"]), -1, dtype=np.int32)
        rev[doc_ids] = np.arange(idx.shape[0], dtype=np.int32)
        removed_ids = np.fromfile(ROOT / "data" / "v7_index" / "near_dup_removed.bin",
                                  dtype="<u4")
        rows = rev[removed_ids]
        rlc = lc_code_of_shard[idx[rows, 0].astype(np.int64)]
        doc_counts = doc_counts - np.bincount(rlc, minlength=len(lc_names))
        for r, ln in zip(rlc, idx[rows, 2].astype(np.uint64)):
            token_sums[r] -= ln
        by_lc = {n: int(token_sums[i]) for i, n in enumerate(lc_names)}
        docs_lc = {n: int(doc_counts[i]) for i, n in enumerate(lc_names)}
    by_cat = {}
    for n, tok in by_lc.items():
        cat = n.split("/", 1)[1]
        by_cat[cat] = by_cat.get(cat, 0) + tok

    total_tokens = int(manifest["total_tokens"])
    total_docs = int(manifest["total_documents"])
    holdout_tokens = int(holdout["tokens"])
    holdout_docs = int(holdout["documents"])
    removed_tokens = int(manifest["removed_tokens"])
    removed_docs = int(manifest["removed_documents"])
    train_tokens = index_tokens - bench_in_index_tokens - near_removed_tokens
    train_docs = int(idx.shape[0]) - bench_in_index - near_removed_docs

    partition = holdout_tokens + removed_tokens + bench_in_index_tokens + near_removed_tokens + train_tokens
    payload = {
        "schema": "bozkurt.final_index/7-main",
        "corpus": manifest["master"],
        "vocab_size": holdout["vocab_size"],
        "vocab_fingerprint": holdout["vocab_fingerprint"],
        "tokenizer": {
            "vocab_size": holdout["vocab_size"],
            "fingerprint": holdout["vocab_fingerprint"],
        },
        "main": {
            "by_lang_category_train": dict(sorted(by_lc.items())),
            "docs_by_lang_category_train": dict(sorted(docs_lc.items())),
            "by_category_train": dict(sorted(by_cat.items())),
        },
        "metrics": {
            "total_tokens_bos_eos_included": total_tokens,
            "total_documents": total_docs,
            "holdout": {"documents": holdout_docs, "tokens": holdout_tokens},
            "exact_duplicate_removed": {"documents": removed_docs, "tokens": removed_tokens},
            "benchmark_in_index": {"documents": bench_in_index, "tokens": bench_in_index_tokens},
            "benchmark_records_total": {
                "documents": int(bench.shape[0]),
                "tokens": bench_tokens,
                "note": (
                    "Tamami dusulse {:,} token fazladan cikarilir; bu kayitlar "
                    "holdout bandinda veya exact kopyadir.".format(
                        bench_tokens - bench_in_index_tokens
                    )
                ),
            },
            "near_duplicate_removed": {
                "documents": near_removed_docs,
                "tokens": near_removed_tokens,
                "applied_to_index": near_keep is not None,
                "keep_rule": near_keep.get("keep_rule") if near_keep else None,
            },
            "train_final": {"documents": train_docs, "tokens": train_tokens},
            "near_duplicate_pairs_report": {
                "candidate_pairs": near.get("candidate_pairs"),
                "confirmed_pairs": near.get("confirmed_pairs"),
                "note": "Ciftler near_dup_keep ile bilesenlere ayrilip indekse uygulandi (bkz. near_duplicate_removed).",
            },
        },
        "partition_proof": {
            "formula": "total = holdout + exact_dup + benchmark_in_index + near_dup + train_final",
            "total": total_tokens,
            "sum": partition,
            "ok": partition == total_tokens,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2))
    print("partition:", partition, "==", total_tokens, "->", partition == total_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
