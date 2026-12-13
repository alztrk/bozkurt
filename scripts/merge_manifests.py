"""TR ve EN dil manifestlerini tek tokenizer manifestinde birlestirir.

Cikti satirlari: shard,record,lang,confidence,category
shard alani data/filtered kokune gore goreceli yoldur (tr/... , en/...).
"""

import argparse
import csv
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Dil manifestlerini birlestir.")
    parser.add_argument("--tr", type=Path, default=Path("data/filtered/tr/language_manifest.csv"))
    parser.add_argument("--en", type=Path, default=Path("data/filtered/en/language_manifest.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/filtered/language_manifest_all.csv"))
    args = parser.parse_args()

    rows = []
    for lang_prefix, manifest in (("tr", args.tr), ("en", args.en)):
        with open(manifest, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows.append(
                    (
                        f"{lang_prefix}/{row['shard']}",
                        row["record"],
                        row["lang"],
                        row["confidence"],
                        row.get("category", ""),
                    )
                )
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["shard", "record", "lang", "confidence", "category"])
        writer.writerows(rows)
    print(f"birlesik manifest: {args.output} ({len(rows)} kayit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
