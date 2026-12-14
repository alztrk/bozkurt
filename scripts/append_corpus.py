"""Yeni filtrelenmis/tokenize edilmis veriyi mevcut havuzun USTUNE ekler (silmeden).

Filtre ve tokenizer ciktilari her zaman shard_00000'dan baslar; cakismayi
onlemek icin dosyalar `<prefix>_shard_XXXXX` adiyla kopyalanir. Metin (txt)
modunda hedef dizindeki `language_manifest.csv` de yeni isimlerle guncellenir.

Kullanim:
    # filtrelenmis metin ekleme
    python scripts/append_corpus.py --source data/filtered/math2 --target data/filtered/en/math --prefix m2 --kind txt
    # tokenize edilmis shard ekleme
    python scripts/append_corpus.py --source data/tokenized-staging/math2 --target data/tokenized/en/math --prefix m2 --kind btok

Kurallar:
- Hedefte ayni adli dosya varsa hata verir (idempotent degil, bilincli).
- txt modunda kaynak manifest yoksa uyarir, manifest'e dokunmaz.
- Manifest satirlari appenda yazilir (tam yeniden yazim yok, hizli).
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path


def append_files(source: Path, target: Path, prefix: str, suffix: str) -> list[Path]:
    target.mkdir(parents=True, exist_ok=True)
    moved: list[Path] = []
    for path in sorted(source.glob(f"*{suffix}")):
        new_name = f"{prefix}_{path.name}"
        destination = target / new_name
        if destination.exists():
            raise SystemExit(f"cakisma: {destination} zaten var (prefix degistir)")
        shutil.copy2(path, destination)
        moved.append(destination)
    if not moved:
        raise SystemExit(f"kaynakta *{suffix} yok: {source}")
    return moved


def append_manifest(source_manifest: Path, target_manifest: Path, prefix: str) -> int:
    if not source_manifest.exists():
        print(f"UYARI: kaynak manifest yok ({source_manifest}); manifest guncellenmedi",
              file=sys.stderr)
        return 0
    rows = []
    with open(source_manifest, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        for row in reader:
            row["shard"] = f"{prefix}_{row['shard']}"
            rows.append(row)
    if not rows:
        return 0
    existed = target_manifest.exists()
    with open(target_manifest, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not existed:
            writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Havuza silmeden ekleme.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--prefix", type=str, required=True,
                        help="shard adi on eki (orn. m2, trnews2)")
    parser.add_argument("--kind", choices=("txt", "btok"), required=True)
    args = parser.parse_args()

    if not args.source.is_dir():
        raise SystemExit(f"kaynak dizin yok: {args.source}")
    suffix = ".txt" if args.kind == "txt" else ".btok"
    moved = append_files(args.source, args.target, args.prefix, suffix)
    print(f"eklendi: {len(moved)} dosya -> {args.target} (prefix={args.prefix})")
    if args.kind == "txt":
        added = append_manifest(
            args.source / "language_manifest.csv",
            args.target / "language_manifest.csv",
            args.prefix,
        )
        print(f"manifest satiri eklendi: {added}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
