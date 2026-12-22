"""tokenized_v7 shard'larini dil basina tek .btok dosyasi altinda birlestirir.

Amaç: sonraki VM kurulumunda 16.481 küçük dosya yerine 2 büyük dosya indirmek
(dosya basina API gecikmesi kalkar). Token sirasi, sözlük boyutu ve parmak izi
korunur; doğrulama birlestirme sonrasi yapilir.

Kullanim:
    python scripts/merge_tokenized_shards.py \
        --source /content/data/tokenized_v7 --out /content/work/merged_v7

Cikti: <out>/tokenized_v7/{en,tr}/shard_00000.btok
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.dataset.btid import HEADER, load_shard  # noqa: E402


def merge_dir(source_dir: Path, target: Path) -> tuple[int, int]:
    """Dizindeki (alt klasörler dahil) tüm shard'lari sirayla tek dosyada birlestirir."""
    shards = sorted(source_dir.rglob("*.btok"))
    if not shards:
        raise SystemExit(f"shard yok: {source_dir}")
    vocab_size = None
    fingerprint = None
    total = 0
    for path in shards:
        shard = load_shard(path)
        if vocab_size is None:
            vocab_size, fingerprint = shard.vocab_size, shard.fingerprint
        elif (shard.vocab_size, shard.fingerprint) != (vocab_size, fingerprint):
            raise SystemExit(f"uyumsuz shard basligi: {path}")
        total += len(shard)
    expected = HEADER.size + total * 2
    if target.exists() and target.stat().st_size == expected:
        return total, len(shards)  # zaten dogru: yeniden yazma
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as out:
        out.write(HEADER.pack(b"BTID", 2, 0, vocab_size, fingerprint))
        for path in shards:
            shard = load_shard(path)
            out.write(np.asarray(shard.tokens, dtype="<u2").tobytes())
    merged = load_shard(target)
    if len(merged) != total or merged.fingerprint != fingerprint:
        raise SystemExit(
            f"dogrulama basarisiz: {len(merged)} != {total} "
            f"ya da parmak izi farkli")
    return total, len(shards)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for lang_dir in sorted(p for p in args.source.iterdir() if p.is_dir()):
        target = args.out / args.source.name / lang_dir.name / "shard_00000.btok"
        total, count = merge_dir(lang_dir, target)
        print(f"{lang_dir.name}: {count} shard -> {target} ({total} token)",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
