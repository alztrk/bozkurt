"""tokenized_v7 shard'larini birlestirir; istenirse birden fazla dosyaya boler.

Amaç: sonraki VM kurulumunda 16.481 küçük dosya yerine az sayida büyük dosya
indirmek. Bolme her zaman orijinal shard sinirlarindan yapilir (dokumanlar
BOS...EOS olarak ikiye bolunmez). Token sirasi, sözlük boyutu ve parmak izi
korunur; çikti zaten dogruysa yeniden yazilmaz.

Kullanim:
    python scripts/merge_tokenized_shards.py \
        --source /content/data/tokenized_v7 --out /content/work/merged_v7
    python scripts/merge_tokenized_shards.py \
        --source /content/data/tokenized_v7 --out /content/work/merged_v7 \
        --max-tokens-per-file 2000000000
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.dataset.btid import HEADER, load_shard  # noqa: E402


DEFAULT_TOKENS_PER_FILE = 2_000_000_000  # ~4 GB (uint16)


def plan_files(totals: list[int], max_tokens: int,
               parts: int = 0) -> list[tuple[int, int]]:
    """Shard araliklarini dosyalara böler: [(a, b), ...] (b disarida).

    parts > 0: toplam token parts'a matematiksel olarak esit dagitilir.
    max_tokens > 0: en fazla max_tokens'lik dosyalar.
    Ikisi de 0: otomatik - ~DEFAULT_TOKENS_PER_FILE'lik dosyalar.
    """
    if parts <= 0 and max_tokens <= 0:
        max_tokens = DEFAULT_TOKENS_PER_FILE
    if parts > 0:
        plan = []
        start = 0
        remaining = sum(totals)
        acc = 0
        for i, n in enumerate(totals):
            acc += n
            remaining_parts = parts - len(plan)
            if (remaining_parts > 1 and acc >= remaining / remaining_parts
                    and i + 1 < len(totals)):
                plan.append((start, i + 1))
                start = i + 1
                remaining -= acc
                acc = 0
        plan.append((start, len(totals)))
        return plan
    if max_tokens <= 0:
        return [(0, len(totals))]
    plan = []
    start = 0
    acc = 0
    for i, n in enumerate(totals):
        acc += n
        if acc >= max_tokens and i + 1 < len(totals):
            plan.append((start, i + 1))
            start = i + 1
            acc = 0
    plan.append((start, len(totals)))
    return plan


def merge_dir(source_dir: Path, target_dir: Path,
              max_tokens: int, parts: int = 0) -> tuple[int, int, int]:
    """Dizindeki (alt klasörler dahil) tüm shard'lari birlestirir.

    Dönen: (toplam token, kaynak shard sayisi, yazilan/var olan dosya sayisi).
    """
    shards = sorted(source_dir.rglob("*.btok"))
    if not shards:
        raise SystemExit(f"shard yok: {source_dir}")
    vocab_size = None
    fingerprint = None
    totals: list[int] = []
    for path in shards:
        shard = load_shard(path)
        if vocab_size is None:
            vocab_size, fingerprint = shard.vocab_size, shard.fingerprint
        elif (shard.vocab_size, shard.fingerprint) != (vocab_size, fingerprint):
            raise SystemExit(f"uyumsuz shard basligi: {path}")
        totals.append(len(shard))
    total = sum(totals)
    plan = plan_files(totals, max_tokens, parts)
    target_dir.mkdir(parents=True, exist_ok=True)
    expected_total = 0
    for file_index, (a, b) in enumerate(plan):
        target = target_dir / f"shard_{file_index:05d}.btok"
        file_tokens = sum(totals[a:b])
        expected_total += file_tokens
        expected = HEADER.size + file_tokens * 2
        if target.exists() and target.stat().st_size == expected:
            continue
        with open(target, "wb") as out:
            out.write(HEADER.pack(b"BTID", 2, 0, vocab_size, fingerprint))
            for path in shards[a:b]:
                out.write(np.asarray(load_shard(path).tokens, dtype="<u2").tobytes())
        if target.stat().st_size != expected:
            raise SystemExit(f"dogrulama basarisiz: {target}")
    if expected_total != total:
        raise SystemExit(f"plan tutarsiz: {expected_total} != {total}")
    return total, len(shards), len(plan)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens-per-file", type=int, default=0,
                        help="0: otomatik (~4 GB'lik dosyalar); >0: en fazla bu "
                             "kadar token'lik dosyalara böl (shard sinirlarindan)")
    parser.add_argument("--parts", type=int, default=0,
                        help=">0: toplam token'i bu sayida esit dosyaya böl "
                             "(matematiksel hedef, shard sinirlarindan)")
    args = parser.parse_args()
    for lang_dir in sorted(p for p in args.source.iterdir() if p.is_dir()):
        target_dir = args.out / args.source.name / lang_dir.name
        total, count, files = merge_dir(lang_dir, target_dir,
                                        args.max_tokens_per_file, args.parts)
        print(f"{lang_dir.name}: {count} shard -> {files} dosya "
              f"({target_dir}, {total} token)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
