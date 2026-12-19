"""Nihai veri indeksi: mevcut mantiksal indeksleri TEK manifestte birlestirir.

Bilesenler:
- ana corpus exact-dedup train indeksi (holdout haric)  data/dedup_v6_train
- benchmark dislamalari                              benchmark_exclusions.bin
- staging keep-list referansi                        data/v6_index/staging_keep

Fiziksel kopya uretmez. Her dislama kategorisinin ayrik oldugunu sayisal
olarak kanitlar ve nihai train token sayisini raporlar.

Kullanim:
  python scripts/dataset_expansion/final_index.py \
      --out data/v6_index/final_index_manifest.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT_PERMILLE = 500  # hash_permille < 500 <=> kesir < 0.05


def lang_cat(shard_rel: str) -> tuple[str, str]:
    parts = shard_rel.replace("\\", "/").split("/")
    if len(parts) >= 3:
        return parts[0], parts[1]
    return "und", "general"


def btid_tokens(root: Path) -> int:
    return sum((p.stat().st_size - 20) // 2 for p in root.rglob("*.btok"))


def permille(tokens: np.ndarray, salt: str) -> int:
    import hashlib

    h = hashlib.blake2b(digest_size=8)
    h.update(salt.encode())
    h.update(np.ascontiguousarray(tokens, dtype="<u2").tobytes())
    return int.from_bytes(h.digest(), "little") % 10000


def main() -> int:
    ap = argparse.ArgumentParser(description="Nihai veri indeksi (mantiksal, kopyasiz)")
    ap.add_argument("--dedup-dir", type=Path, default=ROOT / "data" / "dedup_v6_train")
    ap.add_argument("--main-root", type=Path, default=ROOT / "data" / "tokenized_v6")
    ap.add_argument("--holdout", type=Path, default=ROOT / "data" / "subsets_v6" / "holdout")
    ap.add_argument(
        "--staging-manifest",
        type=Path,
        default=ROOT / "data" / "v6_index" / "staging_keep" / "staging_keep_manifest.json",
    )
    ap.add_argument("--global-dedup", type=Path, default=ROOT / "docs" / "v6-global-dedup.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "v6_index" / "final_index_manifest.json")
    ap.add_argument("--sample-check", type=int, default=2000, help="holdout ayriklik ornek sayisi")
    args = ap.parse_args()

    dedup_dir = args.dedup_dir
    manifest = json.loads((dedup_dir / "index_manifest.json").read_text(encoding="utf-8"))
    shards: list[str] = manifest["shards"]
    nshards = len(shards)

    idx = np.memmap(dedup_dir / "index.bin", dtype="<u4", mode="r").reshape(-1, 3)
    index_docs = int(idx.shape[0])
    assert index_docs == int(manifest["documents"]), "index.bin satir sayisi manifest ile uyusmuyor"
    index_tokens = int(manifest["tokens"])

    # Ana corpus toplami ve holdout (BTID basliklarindan).
    main_total_tokens = btid_tokens(args.main_root)
    holdout_tokens = btid_tokens(args.holdout)
    removed_tokens = int(manifest["removed_tokens"])
    removed_docs = int(manifest["removed_documents"])

    # Shard -> (dil, kategori) ve indeks dokuman/token toplamlari.
    shard_lc = [lang_cat(s) for s in shards]
    per_shard = np.zeros(nshards, dtype=np.int64)
    np.add.at(per_shard, idx[:, 0].astype(np.int64), idx[:, 2].astype(np.int64))
    per_shard_docs = np.bincount(idx[:, 0].astype(np.int64), minlength=nshards).astype(np.int64)

    def aggregate(per_shard_tokens: np.ndarray, per_shard_docs_: np.ndarray | None = None):
        by_lc: dict[str, int] = defaultdict(int)
        by_lang: dict[str, int] = defaultdict(int)
        by_cat: dict[str, int] = defaultdict(int)
        docs_lc: dict[str, int] = defaultdict(int)
        for sid, count in enumerate(per_shard_tokens):
            if count == 0:
                continue
            lang, cat = shard_lc[sid]
            key = f"{lang}/{cat}"
            by_lc[key] += int(count)
            by_lang[lang] += int(count)
            by_cat[cat] += int(count)
            if per_shard_docs_ is not None:
                docs_lc[key] += int(per_shard_docs_[sid])
        return dict(sorted(by_lc.items())), dict(sorted(by_lang.items())), dict(sorted(by_cat.items())), dict(sorted(docs_lc.items()))

    index_by_lc, index_by_lang, index_by_cat, index_docs_lc = aggregate(per_shard, per_shard_docs)

    # Benchmark dislamalari.
    bench_raw = np.fromfile(dedup_dir / "benchmark_exclusions.bin", dtype="<u4")
    assert bench_raw.size % 3 == 0, "benchmark_exclusions.bin 12 baytlik kayitlara bolunmuyor"
    bench = bench_raw.reshape(-1, 3)
    bench_docs = int(bench.shape[0])
    bench_tokens = int(bench[:, 2].astype(np.int64).sum())

    keys = (idx[:, 0].astype(np.uint64) << np.uint64(32)) | idx[:, 1].astype(np.uint64)
    bkeys = (bench[:, 0].astype(np.uint64) << np.uint64(32)) | bench[:, 1].astype(np.uint64)
    pos = np.searchsorted(keys, bkeys)
    in_index = np.array(
        [p < len(keys) and keys[p] == k and idx[p, 2] == row[2]
         for p, k, row in zip(pos, bkeys, bench)],
        dtype=bool,
    )

    # Holdout bandi: benchmark kayitlarinin hangi kismi zaten holdout?
    mmap_cache: dict[int, np.ndarray] = {}

    def span(sid: int, start: int, length: int) -> np.ndarray:
        if sid not in mmap_cache:
            mmap_cache[sid] = np.memmap(
                args.main_root / shards[sid], dtype="<u2", mode="r", offset=20
            )
        return mmap_cache[sid][start:start + length]

    bench_holdout = np.zeros(bench_docs, dtype=bool)
    for i, (sid, start, length) in enumerate(bench):
        lang, cat = shard_lc[int(sid)]
        bench_holdout[i] = permille(span(int(sid), int(start), int(length)), f"0:{lang}/{cat}") < HOLDOUT_PERMILLE

    bench_in_index_mask = in_index
    bench_holdout_mask = (~in_index) & bench_holdout
    bench_dup_mask = (~in_index) & (~bench_holdout)

    def tokens_of(mask: np.ndarray) -> int:
        return int(bench[mask, 2].astype(np.int64).sum())

    bench_in_index_tokens = tokens_of(bench_in_index_mask)
    bench_holdout_tokens = tokens_of(bench_holdout_mask)
    bench_dup_tokens = tokens_of(bench_dup_mask)

    # Benchmark cikarilabilir kismi: yalniz tekil train indeksinde olanlar.
    bench_per_shard = np.zeros(nshards, dtype=np.int64)
    np.add.at(
        bench_per_shard,
        bench[bench_in_index_mask, 0].astype(np.int64),
        bench[bench_in_index_mask, 2].astype(np.int64),
    )
    bench_per_shard_docs = np.zeros(nshards, dtype=np.int64)
    np.add.at(
        bench_per_shard_docs,
        bench[bench_in_index_mask, 0].astype(np.int64),
        np.ones(int(bench_in_index_mask.sum()), dtype=np.int64),
    )
    bench_by_lc, bench_by_lang, bench_by_cat, bench_docs_lc = aggregate(
        bench_per_shard, bench_per_shard_docs
    )

    main_train_tokens = index_tokens - bench_in_index_tokens
    main_train_docs = index_docs - int(bench_in_index_mask.sum())
    main_train_by_lc = {
        k: index_by_lc.get(k, 0) - bench_by_lc.get(k, 0)
        for k in sorted(set(index_by_lc) | set(bench_by_lc))
    }
    main_train_by_lc = {k: v for k, v in main_train_by_lc.items() if v}
    main_train_by_lang = {
        k: index_by_lang.get(k, 0) - bench_by_lang.get(k, 0)
        for k in sorted(set(index_by_lang) | set(bench_by_lang))
    }
    main_train_by_lang = {k: v for k, v in main_train_by_lang.items() if v}
    main_train_by_cat = {
        k: index_by_cat.get(k, 0) - bench_by_cat.get(k, 0)
        for k in sorted(set(index_by_cat) | set(bench_by_cat))
    }
    main_train_by_cat = {k: v for k, v in main_train_by_cat.items() if v}
    main_train_docs_lc = {
        k: index_docs_lc.get(k, 0) - bench_docs_lc.get(k, 0)
        for k in sorted(set(index_docs_lc) | set(bench_docs_lc))
    }
    main_train_docs_lc = {k: v for k, v in main_train_docs_lc.items() if v}
    main_train_docs_cat: dict[str, int] = defaultdict(int)
    for key, count in main_train_docs_lc.items():
        main_train_docs_cat[key.split("/", 1)[1]] += count
    main_train_docs_cat = dict(sorted(main_train_docs_cat.items()))

    # Holdout ayriklik ornegi: indeksteki dokumanlar holdout bandinda olmamali.
    step = max(1, index_docs // max(1, args.sample_check))
    sample_violations = 0
    sample_checked = 0
    for i in range(0, index_docs, step):
        sid, start, length = (int(x) for x in idx[i])
        lang, cat = shard_lc[sid]
        sample_checked += 1
        if permille(span(sid, start, length), f"0:{lang}/{cat}") < HOLDOUT_PERMILLE:
            sample_violations += 1

    # Holdout dokuman sayisi: global rapor (main_holdout_docs) ile tutarli olmali.
    global_dedup = json.loads(args.global_dedup.read_text(encoding="utf-8")) if args.global_dedup.exists() else {}
    holdout_docs = int(global_dedup.get("main_holdout_docs", 0))
    main_total_docs = index_docs + removed_docs + holdout_docs

    # Staging keep-list.
    staging = json.loads(args.staging_manifest.read_text(encoding="utf-8"))
    st_tot = staging["totals"]
    staging_tokens = int(st_tot["tokens"])
    staging_kept_tokens = int(st_tot["kept_tokens"])
    staging_dup_main = int(st_tot["dup_main_tokens"])
    staging_dup_holdout = int(st_tot["dup_holdout_tokens"])
    staging_dup_staging = int(st_tot["dup_staging_tokens"])

    # Staging kept (dil, kategori) dagilimi.
    st_by_lc: dict[str, int] = defaultdict(int)
    st_by_lang: dict[str, int] = defaultdict(int)
    st_by_cat: dict[str, int] = defaultdict(int)
    st_by_collection: dict[str, dict] = defaultdict(lambda: {"docs": 0, "kept": 0, "tokens": 0, "kept_tokens": 0})
    for row in staging["files"]:
        kept = int(row["kept_tokens"])
        if kept == 0:
            continue
        key = f"{row['lang']}/{row['category']}"
        st_by_lc[key] += kept
        st_by_lang[row["lang"]] += kept
        st_by_cat[row["category"]] += kept
        collection = Path(row["root"]).name
        entry = st_by_collection[collection]
        entry["docs"] += int(row["docs"])
        entry["kept"] += int(row["kept"])
        entry["tokens"] += int(row["tokens"])
        entry["kept_tokens"] += kept
    st_by_lc = dict(sorted(st_by_lc.items()))
    st_by_lang = dict(sorted(st_by_lang.items()))
    st_by_cat = dict(sorted(st_by_cat.items()))
    st_by_collection = dict(sorted(st_by_collection.items()))

    final_by_lc = {
        k: main_train_by_lc.get(k, 0) + st_by_lc.get(k, 0)
        for k in sorted(set(main_train_by_lc) | set(st_by_lc))
    }
    final_by_lang = {
        k: main_train_by_lang.get(k, 0) + st_by_lang.get(k, 0)
        for k in sorted(set(main_train_by_lang) | set(st_by_lang))
    }
    final_by_cat = {
        k: main_train_by_cat.get(k, 0) + st_by_cat.get(k, 0)
        for k in sorted(set(main_train_by_cat) | set(st_by_cat))
    }
    final_train_tokens = main_train_tokens + staging_kept_tokens

    # Kesisim kanitlari.
    main_partition = holdout_tokens + removed_tokens + bench_in_index_tokens + main_train_tokens
    staging_partition = (
        staging_kept_tokens + staging_dup_main + staging_dup_holdout + staging_dup_staging
    )
    crosscheck = {
        "main_train_unique_tokens_report": global_dedup.get("main_train_unique_tokens"),
        "main_train_unique_tokens_local": index_tokens,
        "overlap_main_tokens_report": global_dedup.get("overlap_main_tokens"),
        "overlap_main_tokens_local": staging_dup_main,
        "overlap_holdout_tokens_report": global_dedup.get("overlap_holdout_tokens"),
        "overlap_holdout_tokens_local": staging_dup_holdout,
        "dup_within_staging_tokens_report": global_dedup.get("dup_within_staging_tokens"),
        "dup_within_staging_tokens_local": staging_dup_staging,
        "staging_tokens_report": global_dedup.get("staging_tokens"),
        "staging_tokens_local": staging_tokens,
        "global_unique_tokens_report": global_dedup.get("global_unique_tokens"),
        "global_unique_tokens_local_pre_benchmark": index_tokens + staging_kept_tokens,
    }
    crosscheck["all_match"] = all(
        crosscheck[a] == crosscheck[b]
        for a, b in [
            ("main_train_unique_tokens_report", "main_train_unique_tokens_local"),
            ("overlap_main_tokens_report", "overlap_main_tokens_local"),
            ("overlap_holdout_tokens_report", "overlap_holdout_tokens_local"),
            ("dup_within_staging_tokens_report", "dup_within_staging_tokens_local"),
            ("staging_tokens_report", "staging_tokens_local"),
            ("global_unique_tokens_report", "global_unique_tokens_local_pre_benchmark"),
        ]
    )

    report = {
        "schema": "bozkurt.final_index/1",
        "generated_by": "scripts/dataset_expansion/final_index.py",
        "physical_copy": False,
        "tokenizer": {
            "vocab": str(ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"),
            "vocab_size": manifest.get("vocab_size"),
            "fingerprint": manifest.get("vocab_fingerprint"),
        },
        "sources": {
            "main_btid": str(args.main_root),
            "main_index": str(dedup_dir),
            "holdout": str(args.holdout),
            "staging_keep": str(args.staging_manifest),
            "staging_keep_list": str(args.staging_manifest.parent / "staging_keep.bin"),
        },
        "main": {
            "total": {"docs": main_total_docs, "tokens": main_total_tokens},
            "holdout": {"docs": holdout_docs, "tokens": holdout_tokens},
            "exact_dup_removed": {"docs": removed_docs, "tokens": removed_tokens},
            "unique_train_index": {"docs": index_docs, "tokens": index_tokens},
            "benchmark": {
                "records": bench_docs,
                "tokens": bench_tokens,
                "in_train_index": {"records": int(bench_in_index_mask.sum()), "tokens": bench_in_index_tokens},
                "already_holdout": {"records": int(bench_holdout_mask.sum()), "tokens": bench_holdout_tokens},
                "already_exact_dup": {"records": int(bench_dup_mask.sum()), "tokens": bench_dup_tokens},
                "note": "Yalniz in_train_index cikarilir; digerleri zaten holdout/kopya kategorisindedir, tekrar dusulmez.",
            },
            "train_final": {"docs": main_train_docs, "tokens": main_train_tokens},
            "by_lang_category_train": main_train_by_lc,
            "by_lang_train": main_train_by_lang,
            "by_category_train": main_train_by_cat,
            "docs_by_lang_category_train": main_train_docs_lc,
            "docs_by_category_train": main_train_docs_cat,
        },
        "staging": {
            "total": {
                "docs": int(st_tot["docs"]),
                "tokens": staging_tokens,
            },
            "kept": {"records": int(st_tot["kept"]), "tokens": staging_kept_tokens},
            "dup_main": {"records": int(st_tot["dup_main"]), "tokens": staging_dup_main},
            "dup_holdout": {"records": int(st_tot["dup_holdout"]), "tokens": staging_dup_holdout},
            "dup_staging": {"records": int(st_tot["dup_staging"]), "tokens": staging_dup_staging},
            "invalid_utf8": int(st_tot["invalid_utf8"]),
            "by_collection": st_by_collection,
            "by_lang_category_kept": st_by_lc,
            "by_lang_kept": st_by_lang,
            "by_category_kept": st_by_cat,
        },
        "final": {
            "train_tokens": final_train_tokens,
            "main_train_tokens": main_train_tokens,
            "staging_kept_tokens": staging_kept_tokens,
            "by_lang": final_by_lang,
            "by_category": final_by_cat,
            "by_lang_category": final_by_lc,
        },
        "checks": {
            "main_partition": {
                "formula": "main_total = holdout + exact_dup + benchmark_in_index + train_final",
                "values": {
                    "main_total": main_total_tokens,
                    "holdout": holdout_tokens,
                    "exact_dup": removed_tokens,
                    "benchmark_in_index": bench_in_index_tokens,
                    "train_final": main_train_tokens,
                },
                "sum": main_partition,
                "ok": main_partition == main_total_tokens,
            },
            "staging_partition": {
                "formula": "staging_total = kept + dup_main + dup_holdout + dup_staging",
                "sum": staging_partition,
                "total": staging_tokens,
                "ok": staging_partition == staging_tokens,
            },
            "benchmark_holdout_disjoint": int((bench_in_index_mask & bench_holdout).sum()) == 0,
            "holdout_band_sample": {
                "checked": sample_checked,
                "violations": sample_violations,
                "seed_salt": "0:{lang}/{cat}",
                "permille_threshold": HOLDOUT_PERMILLE,
            },
            "global_dedup_crosscheck": crosscheck,
        },
        "notes": [
            "Bu manifest mantiksal referanstir; BTID/metin kopyasi uretmez.",
            "Benchmark kayitlarinin tamami egitimden cikarilacak sanildiginda 528.622 token fazladan dusulur: bu kayitlar tekil train indeksinde yoktur (280 holdout bandi, 12 exact-kopya muhasebesi).",
            "global_unique_tokens raporu benchmark dislamasindan once olculmustur; bu yuzden final train ile arasinda benchmark_in_index kadar fark vardir.",
            "Staging karar sirasi: ana train -> holdout -> staging ici kopya -> tut; kategoriler ayriktir.",
            "Staging toplami yalnizca train koludur (text); eval_text/eval kollari keep-list'e alinmaz.",
        ],
    }
    if not (report["checks"]["main_partition"]["ok"] and report["checks"]["staging_partition"]["ok"]):
        raise SystemExit("PARTITION KONTROLU BASARISIZ: " + json.dumps(report["checks"], indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(args.out)

    print(f"ana corpus: toplam {main_total_tokens:,} token")
    print(f"  holdout        : {holdout_tokens:,}")
    print(f"  exact kopya    : {removed_tokens:,}")
    print(f"  benchmark(train): {bench_in_index_tokens:,} (indekste olmayan {bench_tokens-bench_in_index_tokens:,} zaten disarida)")
    print(f"  train final    : {main_train_tokens:,}")
    print(f"staging: toplam {staging_tokens:,} | tutulan {staging_kept_tokens:,} | ana {staging_dup_main:,} | holdout {staging_dup_holdout:,} | staging-ici {staging_dup_staging:,}")
    print(f"NIHAI TRAIN TOKEN: {final_train_tokens:,}")
    print(f"  dil: {final_by_lang}")
    print(f"  kategori: {final_by_cat}")
    print(f"cikti: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
