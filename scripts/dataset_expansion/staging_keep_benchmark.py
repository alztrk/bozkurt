"""Staging keep-list'ten benchmark dislamalarini cikarir.

staging_keep yeniden kosmadan (24B token yeniden tokenize etmeden):
- staging_keep.bin: (file_id, record_no) tutulan kayitlar
- staging_benchmark_exclusions.bin: (contam_file_id, record_no, len)
- staging_text_files.tsv: contam_file_id -> data/dataset_expansion'a gore yol
- staging_keep_manifest.json: file_id -> (root, rel)

Eslesen ve tutulan kayitlar yeni "dup_benchmark" kategorisine tasinir.
Token muhasebesi: exclusion len icerik tokeni; staging_keep BOS/EOS dahil
kullandigi icin kayit basina +2 eklenir.

Kullanim:
  python scripts/dataset_expansion/staging_keep_benchmark.py
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read_pairs(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<u4")
    if raw.size % 2:
        raise SystemExit(f"keep-list cift uzunlugu tutmuyor: {path}")
    return raw.reshape(-1, 2)


def read_triples(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype="<u4")
    if raw.size % 3:
        raise SystemExit(f"kayit uzunlugu 3'un kati degil: {path}")
    return raw.reshape(-1, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description="Keep-list benchmark dislamasi")
    ap.add_argument("--keep-dir", type=Path, default=ROOT / "data" / "v6_index" / "staging_keep")
    ap.add_argument("--exclusions", type=Path,
                    default=ROOT / "data" / "v7_index" / "staging_benchmark_exclusions.bin")
    ap.add_argument("--file-list", type=Path,
                    default=ROOT / "data" / "v7_index" / "staging_text_files.tsv")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "v7_index" / "staging_keep_bench")
    ap.add_argument("--single-root", action="store_true",
                    help="keep-list tek kok altinda; kontaminasyon dosya id'leri birebir ayni")
    args = ap.parse_args()

    manifest = json.loads((args.keep_dir / "staging_keep_manifest.json").read_text(encoding="utf-8"))
    # file_id -> (root tam yol, rel)
    files = {int(r["id"]): (str(Path(r["root"])), r["path"]) for r in manifest["files"]}
    key_to_id = {(Path(root).name, rel): fid for fid, (root, rel) in files.items()}
    rel_to_id = {rel: fid for fid, (_root, rel) in files.items()}

    contam_files = {}
    for line in args.file_list.read_text(encoding="utf-8").splitlines():
        if line.strip():
            fid, rel = line.split("\t", 1)
            contam_files[int(fid)] = rel

    # Benchmark dislamalarini staging_keep uzayina cevir.
    excl = read_triples(args.exclusions)
    wanted: dict[tuple[int, int], int] = {}
    unmatched = 0
    for cfid, record_no, length in excl:
        rel = contam_files.get(int(cfid))
        if rel is None:
            unmatched += 1
            continue
        collection, _, rest = rel.partition("/")
        fid = rel_to_id.get(rel) if args.single_root else key_to_id.get((collection, rest))
        if fid is None:
            unmatched += 1
            continue
        key = (int(fid), int(record_no))
        wanted[key] = max(wanted.get(key, 0), int(length))
    if unmatched:
        raise SystemExit(f"{unmatched} dislama kaydi staging dosya listesiyle eslesmedi")

    keep = read_pairs(args.keep_dir / "staging_keep.bin")
    keep_keys = {(int(a), int(b)) for a, b in keep}
    removed = [(f, r, ln) for (f, r), ln in wanted.items() if (f, r) in keep_keys]
    removed_set = {(f, r) for f, r, _ in removed}
    new_keep = np.array([(a, b) for a, b in keep if (int(a), int(b)) not in removed_set],
                        dtype="<u4").reshape(-1, 2)
    removed_tokens = sum(ln + 2 for _, _, ln in removed)  # BOS + EOS

    args.out_dir.mkdir(parents=True, exist_ok=True)
    new_keep.tofile(args.out_dir / "staging_keep.bin")

    by_file: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    by_coll: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for f, _r, ln in removed:
        by_file[f][0] += 1
        by_file[f][1] += ln + 2
        root, _rel = files[f]
        by_coll[Path(root).name][0] += 1
        by_coll[Path(root).name][1] += ln + 2
        by_lang[manifest["files"][f]["lang"]][0] += 1
        by_lang[manifest["files"][f]["lang"]][1] += ln + 2

    # Guncel manifest (orijinal sema korunur; yeni dup_benchmark kategorisi).
    updated = json.loads(json.dumps(manifest))
    for row in updated["files"]:
        d, t = by_file.get(int(row["id"]), (0, 0))
        row["kept"] -= d
        row["kept_tokens"] -= t
        row["dup_benchmark"] = d
        row["dup_benchmark_tokens"] = t
    for group, removals in (("by_collection", by_coll), ("by_lang", by_lang)):
        for name, (d, t) in removals.items():
            entry = updated[group].setdefault(name, {})
            entry["kept"] = entry.get("kept", 0) - d
            entry["kept_tokens"] = entry.get("kept_tokens", 0) - t
            entry["dup_benchmark"] = entry.get("dup_benchmark", 0) + d
            entry["dup_benchmark_tokens"] = entry.get("dup_benchmark_tokens", 0) + t
    updated["totals"]["kept"] -= len(removed)
    updated["totals"]["kept_tokens"] -= int(removed_tokens)
    updated["totals"]["dup_benchmark"] = len(removed)
    updated["totals"]["dup_benchmark_tokens"] = int(removed_tokens)
    updated["keep_list"] = str(args.out_dir / "staging_keep.bin")
    updated["benchmark_exclusions"] = str(args.exclusions)
    updated["supersedes"] = str(args.keep_dir / "staging_keep_manifest.json")
    (args.out_dir / "staging_keep_manifest.json").write_text(
        json.dumps(updated, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "schema": "bozkurt.staging_keep_benchmark/1",
        "source_keep": str(args.keep_dir / "staging_keep.bin"),
        "exclusions": str(args.exclusions),
        "kept_before": int(keep.shape[0]),
        "benchmark_records": int(excl.shape[0]),
        "benchmark_unique_positions": len(wanted),
        "removed_from_keep": {"documents": len(removed), "tokens": int(removed_tokens)},
        "kept_after": int(new_keep.shape[0]),
        "kept_tokens_before": manifest["totals"]["kept_tokens"],
        "kept_tokens_after": int(manifest["totals"]["kept_tokens"]) - int(removed_tokens),
        "by_file": {str(f): {"documents": d, "tokens": t} for f, (d, t) in sorted(by_file.items())},
        "note": "Yalnizca mevcut keep-list'te tutulan kayitlar cikarildi; token = icerik + BOS/EOS.",
    }
    (args.out_dir / "staging_keep_benchmark_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_file"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
