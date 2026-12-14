"""Filtrelenmis yeni bir havuzu kategoriye ayirip mevcut dil havuzuna EKLER.

Mevcut `data/filtered/<dil>/language_manifest.csv` dosyasina yeni satirlar
appenda yazilir; her kategori kendi son shard numarasindan devam eder
(shard_00246.txt gibi), boylece hicbir dosya ezilmez.

Kullanim:
    python scripts/append_filtered_categories.py \
        --source data/filtered/en/general-wiki2 \
        --lang en \
        --target-root data/filtered/en \
        --manifest data/filtered/en/language_manifest.csv
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from download_corpus import (  # noqa: E402
    CULTURE_KEYWORDS,
    HISTORY_KEYWORDS,
    contains_keyword,
)

SHARD_MAX_BYTES = 4 * 1024 * 1024
CATEGORIES = ("general", "culture", "history")


def split_records(text: str) -> list[str]:
    records, current = [], []
    for line in text.split("\n"):
        line = line.rstrip("\r")
        if line.strip() == "":
            if current:
                records.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        records.append("\n".join(current))
    return records


def classify(record: str, lang: str) -> str:
    head = record[:4000]
    if contains_keyword(head, HISTORY_KEYWORDS[lang]):
        return "history"
    if contains_keyword(head, CULTURE_KEYWORDS[lang]):
        return "culture"
    return "general"


def next_index(directory: Path) -> int:
    existing = sorted(directory.glob("shard_*.txt"))
    if not existing:
        return 0
    return max(int(p.stem.split("_")[1]) for p in existing) + 1


class Writer:
    def __init__(self, directory: Path, start: int) -> None:
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.index = start
        self.records: list[str] = []
        self.bytes = 0
        self.rows: list[tuple[str, int, str, float, str]] = []

    def add(self, record: str, lang: str, conf: float, category: str) -> None:
        self.records.append(record)
        self.bytes += len(record.encode("utf-8")) + 2
        self.rows.append((f"{category}/shard_{self.index:05d}.txt", len(self.records), lang, conf, category))
        if self.bytes >= SHARD_MAX_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.records:
            return
        path = self.directory / f"shard_{self.index:05d}.txt"
        path.write_text("\n\n".join(self.records) + "\n", encoding="utf-8")
        self.index += 1
        self.records, self.bytes = [], 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Filtreli havuzu kategoriyle ekle.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--lang", choices=("tr", "en"), required=True)
    parser.add_argument("--target-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    if not args.source.is_dir():
        raise SystemExit(f"kaynak yok: {args.source}")

    lang_map: dict[tuple[str, int], tuple[str, float]] = {}
    source_manifest = args.source / "language_manifest.csv"
    if source_manifest.exists():
        with open(source_manifest, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                lang_map[(row["shard"], int(row["record"]))] = (
                    row["lang"], float(row["confidence"])
                )
    else:
        print("UYARI: kaynak manifest yok; dil etiketleri varsayilan", file=sys.stderr)

    writers = {
        cat: Writer(args.target_root / cat, next_index(args.target_root / cat))
        for cat in CATEGORIES
    }
    counts = {cat: 0 for cat in CATEGORIES}
    for shard_path in sorted(args.source.glob("*.txt")):
        text = shard_path.read_text(encoding="utf-8")
        for number, record in enumerate(split_records(text), start=1):
            lang, conf = lang_map.get((shard_path.name, number), ("und", 0.0))
            category = classify(record, args.lang)
            writers[category].add(record, lang, conf, category)
            counts[category] += 1
    for writer in writers.values():
        writer.flush()

    rows = [row for writer in writers.values() for row in writer.rows]
    existed = args.manifest.exists()
    with open(args.manifest, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if not existed:
            writer.writerow(["shard", "record", "lang", "confidence", "category"])
        writer.writerows(rows)
    print(f"eklendi: {counts} | manifest satiri: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
