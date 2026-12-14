"""open-web-math veri setinden matematik metni indirir (licence: ODC-By).

Kullanim: python scripts/download_math_web.py --limit 400000 --out data/raw/en/math2
"""

import argparse
from pathlib import Path

from download_corpus import ShardWriter


def main() -> int:
    parser = argparse.ArgumentParser(description="open-web-math indirici.")
    parser.add_argument("--limit", type=int, default=400_000)
    parser.add_argument("--out", type=Path, default=Path("data/raw/en/math2"))
    args = parser.parse_args()

    from datasets import load_dataset

    writer = ShardWriter(args.out)
    dataset = load_dataset(
        "open-web-math/open-web-math", split="train", streaming=True
    )
    for row in dataset:
        text = str(row.get("text") or "").strip()
        if text:
            writer.add(text)
        if writer.total_records >= args.limit:
            break
    writer.flush()
    print(f"yazilan kayit: {writer.total_records} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
