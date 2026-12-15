"""HPLT 3.0 TR jsonl.zst shard akisini ShardWriter ham shard'lara yazar.

Akilli akis: oncekilerin tamamini indirmeden ilk N dokumani isler; bellek
kayit kayit akar (zstd stream_reader). Cikti: data/raw/<out> altinda
download_corpus.ShardWriter formatinda ham shard'lar.
"""

import argparse
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import zstandard  # noqa: E402

from download_corpus import ShardWriter  # noqa: E402

BASE_TEMPLATE = "https://data.hplt-project.org/three/sorted/{prefix}"


def record_text(row: dict) -> str:
    value = row.get("text")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(v) for v in value)
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="HPLT 3.0 TR akisli ingest.")
    parser.add_argument("--shard", default="10_1.jsonl.zst")
    parser.add_argument("--prefix", default="tur_Latn",
                        help="dil kodu (tur_Latn | eng_Latn)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1_500_000)
    parser.add_argument("--skip", type=int, default=0)
    args = parser.parse_args()

    url = f"{BASE_TEMPLATE.format(prefix=args.prefix)}/{args.shard}"
    writer = ShardWriter(args.out)
    req = urllib.request.Request(url, headers={"User-Agent": "bozkurt-ingest"})
    written = seen = bad = 0
    chars = 0
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        reader = zstandard.ZstdDecompressor().stream_reader(resp)
        with io.TextIOWrapper(reader, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                if seen == 0:
                    print(f"ilk kayit alanlari: {list(row.keys())}", flush=True)
                text = record_text(row)
                if not text.strip():
                    continue
                seen += 1
                if seen <= args.skip:
                    continue
                writer.add(text)
                chars += len(text)
                written += 1
                if written % 250_000 == 0:
                    print(f"yazilan: {written} ({time.time()-t0:.0f}s, "
                          f"{chars/1e6:.0f}M char)", flush=True)
                if written >= args.limit:
                    break
    writer.flush()
    print(f"tamam: {written} dokuman, {chars/1e6:.1f}M karakter, "
          f"bozuk={bad}, sure={time.time()-t0:.0f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
