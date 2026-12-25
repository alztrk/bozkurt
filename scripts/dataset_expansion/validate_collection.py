"""Staging koleksiyonunu merge öncesi doğrular (archive/docs/v6-corpus-integration.md).

Kontroller:
- Her BTID shard: magic/sürüm, çift bayt boyu, token < vocab_size,
  BOS/EOS dengesi (load_shard + document_spans).
- Vocab fingerprint'i beklenen sözlükle aynı.
- manifest.csv varsa: doc_hash benzersizliği ve train/eval hash kesişimi = 0.
- (dil,kategori) token toplamları.
- --write-checksums: SHA256SUMS dosyasını atomik yazar.

Kullanım:
  python scripts/dataset_expansion/validate_collection.py \
      --collection <dir> --vocab data/tokenizer_16k_v2.vocab [--write-checksums]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.dataset.btid import load_shard  # noqa: E402
from bozkurt.dataset.vocab import fnv1a64  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Staging koleksiyon doğrulayıcı")
    ap.add_argument("--collection", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--write-checksums", action="store_true")
    args = ap.parse_args()

    expected_fp = fnv1a64(args.vocab.read_bytes())
    errors: list[str] = []
    totals: Counter = Counter()

    for split, sub in (("train", "tokenized"), ("eval", "eval")):
        root = args.collection / sub
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.btok")):
            rel = path.relative_to(root)
            lang = rel.parts[0] if len(rel.parts) >= 3 else "und"
            cat = rel.parts[1] if len(rel.parts) >= 3 else "general"
            try:
                shard = load_shard(path, expected_fingerprint=expected_fp)
            except ValueError as e:
                errors.append(f"{path}: {e}")
                continue
            if path.stat().st_size < 20 or (path.stat().st_size - 20) % 2:
                errors.append(f"{path}: kesik/tek bayt")
            try:
                spans = shard.document_spans()
            except ValueError as e:
                errors.append(f"{path}: {e}")
            else:
                totals[(split, lang, cat)] += len(shard)
                totals[(split, lang, "ALL")] += len(shard)
            shard.close()

    manifest = args.collection / "manifest.csv"
    if manifest.exists():
        rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
        hashes = [r["doc_hash"] for r in rows]
        if len(set(hashes)) != len(hashes):
            errors.append(f"manifest: {len(hashes)-len(set(hashes))} yinelenen doc_hash")
        train = {r["doc_hash"] for r in rows if r["split"] == "train"}
        ev = {r["doc_hash"] for r in rows if r["split"] == "eval"}
        if train & ev:
            errors.append(f"manifest: train/eval kesişimi {len(train & ev)}")
        print(f"manifest: {len(rows):,} satır, {len(train):,} train / {len(ev):,} eval")

    for key in sorted(totals):
        print(f"| {key[0]} | {key[1]} | {key[2]} | {totals[key]:,} |")

    if args.write_checksums:
        lines = []
        for p in sorted(args.collection.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                lines.append(f"{sha256_file(p)}  {p.relative_to(args.collection)}")
        tmp = args.collection / "SHA256SUMS.tmp"
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(args.collection / "SHA256SUMS")
        print(f"SHA256SUMS yazıldı: {len(lines)} dosya")

    if errors:
        print(f"HATA: {len(errors)} sorun")
        for e in errors[:20]:
            print(" -", e)
        return 1
    print("DOĞRULAMA TAMAM: hata yok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
