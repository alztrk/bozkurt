"""Filtrelenmis havuzun henuz tokenize edilmemis shard'larini tokenize edip ekler.

Kural: numarali shard'larda tokenized tarafin son index'i N ise, filtered
tarafin N ve sonrasi "yeni"dir (append sirasinda numaralandirma korunur).
`m2_` gibi prefix'li shard'lar ayrica ele alinir (adlari korunur).

Kullanim:
    python scripts/tokenize_new_shards.py --lang en --categories general culture history
    python scripts/tokenize_new_shards.py --lang en --categories math --prefixed
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = ROOT / "native" / "target" / "release" / (
    "tokenizer.exe" if sys.platform == "win32" else "tokenizer"
)
VOCAB = ROOT / "data" / "tokenizer_16k_v2.vocab"


def max_index(directory: Path, suffix: str) -> int:
    best = -1
    for path in directory.glob(f"*{suffix}"):
        match = re.search(r"(\d+)", path.stem)
        if match:
            best = max(best, int(match.group(1)))
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description="Yeni shard'lari tokenize edip ekle.")
    parser.add_argument("--lang", choices=("tr", "en"), required=True)
    parser.add_argument("--categories", nargs="+", required=True)
    parser.add_argument("--prefixed", action="store_true",
                        help="sadece harf onekli shard'lari (m2_...) isle")
    args = parser.parse_args()

    for category in args.categories:
        filtered = ROOT / "data" / "filtered" / args.lang / category
        tokenized = ROOT / "data" / "tokenized" / args.lang / category
        if not filtered.is_dir():
            print(f"{args.lang}/{category}: filtreli dizin yok, atlandi")
            continue
        tokenized.mkdir(parents=True, exist_ok=True)
        n_tok = max_index(tokenized, ".btok")
        pending: list[Path] = []
        for path in sorted(filtered.glob("*.txt")):
            match = re.search(r"(\d+)", path.stem)
            is_prefixed = not path.stem.startswith("shard_")
            if args.prefixed:
                if is_prefixed:
                    pending.append(path)
            elif not is_prefixed and match and int(match.group(1)) > n_tok:
                pending.append(path)
        if not pending:
            print(f"{args.lang}/{category}: yeni shard yok")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp) / "in"
            staging.mkdir()
            for path in pending:
                shutil.copy2(path, staging / path.name)
            out = Path(tmp) / "out"
            proc = subprocess.run(
                [str(TOKENIZER), "encode-doc-dir", str(VOCAB), str(staging), str(out)],
                capture_output=True, text=True,
            )
            if proc.returncode:
                print(proc.stdout[-500:], proc.stderr[-500:])
                return proc.returncode
            moved = 0
            for btok in out.glob("*.btok"):
                destination = tokenized / btok.name
                if destination.exists():
                    raise SystemExit(f"cakisma: {destination}")
                shutil.move(str(btok), destination)
                moved += 1
        print(f"{args.lang}/{category}: {moved} yeni shard tokenize edildi")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
