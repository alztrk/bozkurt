"""TR derlem kurulumu: ham havuzlari birlestir, filtrele, kategorilere ayir.

Akis:
  raw/tr/general + raw/tr/general-news -> merged_raw (global dedup icin tek kosu)
  -> Rust filter -> filtered/tr-all (+ language_manifest.csv)
  -> anahtar-kelime etiketleme: history > culture > general (bkz. corpus-plan)
  -> filtered/tr/{general,history,culture} + birlesik dil/kategori manifesti
Matematik ayrica filtrelenir ve manifest'e eklenir.

Kullanim: .venv\\Scripts\\python.exe scripts\\build_tr_corpus.py [--workers 8] [--skip-merge]
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from download_corpus import CULTURE_KEYWORDS, HISTORY_KEYWORDS, contains_keyword  # noqa: E402

SHARD_MAX_BYTES = 4 * 1024 * 1024


def find_binary(name: str) -> Path:
    candidates = [
        ROOT / "native" / "target" / "release" / (name + ".exe"),
        ROOT / "native" / "target" / "release" / name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    print("Rust binary'leri derleniyor (cargo build --release)...")
    subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(ROOT / "native" / "Cargo.toml")],
        check=True,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise SystemExit(f"binary bulunamadi: {name}")


def merge_raw(raw_root: Path, merged: Path) -> None:
    merged.mkdir(parents=True, exist_ok=True)
    index = 0
    for source_dir in (raw_root / "general", raw_root / "general-news"):
        if not source_dir.exists():
            continue
        for shard in sorted(source_dir.glob("*.txt")):
            target = merged / f"shard_{index:05d}.txt"
            target.write_bytes(shard.read_bytes())
            index += 1
    print(f"birlesik ham havuz: {index} shard -> {merged}")


class CategoryWriter:
    def __init__(self, base: Path, category: str) -> None:
        self.directory = base / category
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records: list[str] = []
        self.bytes_written = 0
        self.index = 0
        self.manifest_rows: list[tuple[str, int, str, float, str]] = []

    def add(self, record: str, lang: str, confidence: float, category: str) -> tuple[int, int]:
        self.records.append(record)
        self.bytes_written += len(record.encode("utf-8")) + 2
        # Flush oncesi degerleri don (flush sonrasi sayac sifirlanir; EN yolu ile ayni).
        shard_index, record_number = self.index, len(self.records)
        if self.bytes_written >= SHARD_MAX_BYTES:
            self.flush()
        return shard_index, record_number

    def flush(self) -> None:
        if not self.records:
            return
        path = self.directory / f"shard_{self.index:05d}.txt"
        path.write_text("\n\n".join(self.records) + "\n", encoding="utf-8")
        self.index += 1
        self.records = []
        self.bytes_written = 0

    @property
    def current_record_number(self) -> int:
        return len(self.records)


def split_records(text: str) -> list[str]:
    records = []
    current: list[str] = []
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


def classify(record: str) -> str:
    if contains_keyword(record[:4000], HISTORY_KEYWORDS["tr"]):
        return "history"
    if contains_keyword(record[:4000], CULTURE_KEYWORDS["tr"]):
        return "culture"
    return "general"


def run_filter_binary(binary: Path, source: Path, output: Path, workers: int) -> float:
    start = time.time()
    cmd = [str(binary), str(source), str(output)]
    if workers > 0:
        cmd.append(str(workers))
    subprocess.run(cmd, check=True)
    elapsed = time.time() - start
    print(f"filtre suresi: {elapsed:.1f} sn ({source} -> {output})")
    return elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description="TR derlem kurulumu (filtre + kategori ayirimi).")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data" / "raw" / "tr")
    parser.add_argument("--filtered-root", type=Path, default=ROOT / "data" / "filtered" / "tr")
    parser.add_argument("--work", type=Path, default=ROOT / "data" / "work" / "tr")
    parser.add_argument("--workers", type=int, default=0, help="0 = binary varsayilani (paralellik kadar)")
    parser.add_argument("--skip-merge", action="store_true", help="mevcut birlesik havuzu kullan")
    parser.add_argument("--force", action="store_true",
                        help="mevcut filtreli kategori dizinlerini silmeye izin ver")
    args = parser.parse_args()

    binary = find_binary("filter")
    merged_raw = args.work / "merged-raw"
    if not args.skip_merge:
        merge_raw(args.raw_root, merged_raw)
    filtered_all = args.work / "filtered-all"
    if filtered_all.exists():
        import shutil

        shutil.rmtree(filtered_all)
    for category in ("general", "culture", "history", "math"):
        category_dir = args.filtered_root / category
        if category_dir.exists() and list(category_dir.glob("*.txt")) and not args.force:
            raise SystemExit(
                f"{category_dir} dolu; silmek icin --force gerekli "
                "(append edilmis shard'lar bu yolla silinirdi)"
            )
        if category_dir.exists():
            import shutil

            shutil.rmtree(category_dir)
    run_filter_binary(binary, merged_raw, filtered_all, args.workers)

    # Dil manifestini oku: (shard adi, kayit no) -> (lang, confidence)
    lang_map: dict[tuple[str, int], tuple[str, float]] = {}
    with open(filtered_all / "language_manifest.csv", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            lang_map[(row["shard"], int(row["record"]))] = (
                row["lang"],
                float(row["confidence"]),
            )

    writers = {
        category: CategoryWriter(args.filtered_root, category)
        for category in ("general", "culture", "history")
    }
    manifest_rows: list[tuple[str, int, str, float, str]] = []
    for shard_path in sorted(filtered_all.glob("*.txt")):
        text = shard_path.read_text(encoding="utf-8")
        for record_number, record in enumerate(split_records(text), start=1):
            lang, confidence = lang_map.get((shard_path.name, record_number), ("und", 0.0))
            category = classify(record)
            writer = writers[category]
            shard_index, out_record = writer.add(record, lang, confidence, category)
            manifest_rows.append(
                (
                    f"{category}/shard_{shard_index:05d}.txt",
                    out_record,
                    lang,
                    confidence,
                    category,
                )
            )
    for writer in writers.values():
        writer.flush()

    # Matematik: ayri filtrele, manifest'e ekle.
    math_filtered = args.filtered_root / "math"
    math_manifest = math_filtered / "language_manifest.csv"
    if (args.raw_root / "math").exists() and list((args.raw_root / "math").glob("*.txt")):
        run_filter_binary(binary, args.raw_root / "math", math_filtered, args.workers)
        with open(math_manifest, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                manifest_rows.append(
                    (
                        f"math/{row['shard']}",
                        int(row["record"]),
                        row["lang"],
                        float(row["confidence"]),
                        "math",
                    )
                )

    manifest_path = args.filtered_root / "language_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["shard", "record", "lang", "confidence", "category"])
        writer.writerows(manifest_rows)
    print(f"birlesik manifest: {manifest_path} ({len(manifest_rows)} kayit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
