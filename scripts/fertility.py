"""Dil basina token verimliligi (fertility): token/kelime ve token/bayt.

Kullanim: .venv\\Scripts\\python.exe scripts\\fertility.py [--filtered data/filtered] [--tokenized data/tokenized]
"""

import argparse
from pathlib import Path

from bozkurt.dataset import load_shards


def main() -> int:
    parser = argparse.ArgumentParser(description="Fertility olcumu.")
    parser.add_argument("--filtered", type=Path, default=Path("data/filtered"))
    parser.add_argument("--tokenized", type=Path, default=Path("data/tokenized"))
    args = parser.parse_args()

    for lang in ("tr", "en"):
        text_root = args.filtered / lang
        if not text_root.exists():
            continue
        words = 0
        chars = 0
        for path in sorted(text_root.rglob("*.txt")):
            text = path.read_text(encoding="utf-8")
            words += len(text.split())
            chars += len(text)
        tokens = 0
        for shard in load_shards(args.tokenized / lang):
            tokens += len(shard)
            shard.close()
        print(
            f"{lang}: token={tokens:,} kelime={words:,} "
            f"token/kelime={tokens / max(1, words):.3f} "
            f"karakter/token={chars / max(1, tokens):.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
