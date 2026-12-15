"""EN tek-havuz: filtrelenmis genel havuzu tarih/kultur/genel olarak yeniden ayirir.

Ayri indirilen tarih/kultur dizinleri ayni akisin alt kumeleridir (cakisma);
nihai derlem buradan turetilir ve global dedup korunur (filtre asamasinda yapildi).
Matematik ve kod dizinlerine dokunulmaz; birlesik manifest uretilir.

Kullanim: .venv\\Scripts\\python.exe scripts\\build_en_corpus.py
"""

import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from download_corpus import CULTURE_KEYWORDS, HISTORY_KEYWORDS, contains_keyword  # noqa: E402

SHARD_MAX_BYTES = 4 * 1024 * 1024
FILTERED_EN = ROOT / "data" / "filtered" / "en"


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
    head = record[:4000]
    if contains_keyword(head, HISTORY_KEYWORDS["en"]):
        return "history"
    if contains_keyword(head, CULTURE_KEYWORDS["en"]):
        return "culture"
    return "general"


class Writer:
    def __init__(self, base: Path, category: str) -> None:
        self.directory = base / category
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records: list[str] = []
        self.bytes_written = 0
        self.index = 0

    def add(self, record: str, lang: str = "und", confidence: float = 0.0, category: str = "") -> tuple[str, int]:
        self.records.append(record)
        self.bytes_written += len(record.encode("utf-8")) + 2
        shard_name = f"shard_{self.index:05d}.txt"
        record_number = len(self.records)
        if self.bytes_written >= SHARD_MAX_BYTES:
            self.flush()
        return shard_name, record_number

    def flush(self) -> None:
        if not self.records:
            return
        path = self.directory / f"shard_{self.index:05d}.txt"
        path.write_text("\n\n".join(self.records) + "\n", encoding="utf-8")
        self.index += 1
        self.records = []
        self.bytes_written = 0


def main() -> int:
    force = "--force" in sys.argv
    source_dir = FILTERED_EN / "general"
    if not source_dir.exists():
        raise SystemExit(f"kaynak yok: {source_dir}")
    manifest_rows: list[tuple[str, int, str, float, str]] = []
    counts = {"general": 0, "culture": 0, "history": 0}
    source_manifest = source_dir / "language_manifest.csv"
    if not source_manifest.exists():
        # Idempotent yol: havuz zaten ayrilmis; mevcut birlesik manifestin
        # genel/tarih/kultur satirlarini koru, math+kod asagida tazelenir.
        existing = FILTERED_EN / "language_manifest.csv"
        if not existing.exists():
            raise SystemExit(f"manifest yok: {source_manifest} ve {existing}")
        with open(existing, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("category", "") in counts:
                    manifest_rows.append(
                        (
                            row["shard"],
                            int(row["record"]),
                            row["lang"],
                            float(row["confidence"]),
                            row["category"],
                        )
                    )
                    counts[row["category"]] += 1
        print("havuz zaten ayrilmis; mevcut satirlar korunuyor:", counts)
    else:
        # Kaynak havuzlar: genel (OWT2) + varsa general-wiki (Wikipedia EN).
        # Dizin basina ayri lang_map: shard adlari iki havuzda cakisabilir.
        source_dirs = [source_dir]
        wiki_dir = FILTERED_EN / "general-wiki"
        if (wiki_dir / "language_manifest.csv").exists():
            source_dirs.append(wiki_dir)
        lang_maps: dict[Path, dict[tuple[str, int], tuple[str, float]]] = {}
        for src in source_dirs:
            lang_map: dict[tuple[str, int], tuple[str, float]] = {}
            with open(src / "language_manifest.csv", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    lang_map[(row["shard"], int(row["record"]))] = (row["lang"], float(row["confidence"]))
            lang_maps[src] = lang_map

        staging = FILTERED_EN.parent / "en-unified-tmp"
        if staging.exists():
            shutil.rmtree(staging)
        writers = {
            category: Writer(staging, category)
            for category in ("general", "culture", "history")
        }
        for src in source_dirs:
            lang_map = lang_maps[src]
            for shard_path in sorted(src.glob("*.txt")):
                text = shard_path.read_text(encoding="utf-8")
                for record_number, record in enumerate(split_records(text), start=1):
                    lang, confidence = lang_map.get((shard_path.name, record_number), ("und", 0.0))
                    category = classify(record)
                    shard_name, out_record = writers[category].add(record, lang, confidence, category)
                    manifest_rows.append(
                        (f"{category}/{shard_name}", out_record, lang, confidence, category)
                    )
                    counts[category] += 1
        for writer in writers.values():
            writer.flush()

        # Eski dizinleri tek-havuz sonucuyla degistir.
        # Koruma: mevcut kategori dizinleri --force olmadan silinmez
        # (append edilmis veriyi sessizce kaybetmeyi onler).
        if not force:
            for category in ("general", "culture", "history"):
                target = FILTERED_EN / category
                if target.exists() and list(target.glob("*.txt")):
                    raise SystemExit(
                        f"{target} dolu; degistirme icin --force gerekli "
                        "(append edilmis shard'lar bu yolla silinirdi)"
                    )
        for category in ("general", "culture", "history"):
            target = FILTERED_EN / category
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(staging / category), str(target))
        shutil.rmtree(staging, ignore_errors=True)

    # Matematik + kod manifest satirlarini ekle (dizinler oldugu gibi kalir).
    for category in ("math", "code"):
        manifest = FILTERED_EN / category / "language_manifest.csv"
        if not manifest.exists():
            continue
        with open(manifest, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                manifest_rows.append(
                    (
                        f"{category}/{row['shard']}",
                        int(row["record"]),
                        row["lang"],
                        float(row["confidence"]),
                        category,
                    )
                )

    manifest_path = FILTERED_EN / "language_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["shard", "record", "lang", "confidence", "category"])
        writer.writerows(manifest_rows)
    print("kategori kayit sayilari:", counts)
    print(f"birlesik EN manifest: {manifest_path} ({len(manifest_rows)} kayit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
