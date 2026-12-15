"""Temiz OSCAR TR (2301) jsonl akisini ilk N kayda kadar indirip ham shard'lara yazar.

Akilli akisin amaci: tam 18GB'lik dosyayi indirmeden ilk dilimi islemek,
verimi olcup sonra buyutme karari vermek. Bellek: kayit kayit akis.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from download_corpus import ShardWriter  # noqa: E402

URL = ("https://huggingface.co/datasets/turkish-nlp-suite/temiz-OSCAR"
       "/resolve/main/data/train/oscar2301.jsonl")


def record_text(row: dict) -> str:
    for key in ("text", "content"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    for value in row.values():
        if isinstance(value, str) and value.strip():
            return value
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Temiz OSCAR TR pilot indirme (akis).")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1_500_000)
    parser.add_argument("--skip", type=int, default=0,
                        help="bastan atlanacak kayit sayisi (devam indirme)")
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()

    token_path = Path.home() / ".cache" / "huggingface" / "token"
    headers = {"User-Agent": "bozkurt-ingest"}
    if token_path.exists():
        headers["Authorization"] = f"Bearer {token_path.read_text().strip()}"
    writer = ShardWriter(args.out)
    written = 0
    seen = 0
    with urllib.request.urlopen(
            urllib.request.Request(args.url, headers=headers), timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if written == 0:
                print(f"ilk kayit alanlari: {list(row.keys())}", flush=True)
            text = record_text(row)
            if text:
                seen += 1
                if seen <= args.skip:
                    continue
                writer.add(text)
                written += 1
                if written % 250_000 == 0:
                    print(f"yazilan: {written}", flush=True)
            if written >= args.limit:
                break
    writer.flush()
    print(f"tamam: {written} kayit -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
