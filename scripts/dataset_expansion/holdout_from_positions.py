"""Pozisyon listesinden V7 holdout alt kumesini yazar.

Holdout uyeligi, V6 holdout dokumanlarinin V6 corpus icindeki
(shard, yerel dokuman indeksi) konumlariyla belirlenir (holdout_map ciktisi).
tokenized_v6 ve tokenized_v7 ayni kaynak agacindan ayni dokuman sirasiyla
uretildigi icin konumlar tasinabilir; token hash'leri tasinmaz. Boylece eski
holdout kayitlari egitime sizmaz.

Kullanim:
  python scripts/dataset_expansion/holdout_from_positions.py \
      --corpus data/tokenized_v7 --positions <pozisyon.tsv> \
      --out data/subsets_v7/holdout
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bozkurt.dataset.btid import load_shard  # noqa: E402
from bozkurt.dataset.subset import _ShardWriter  # noqa: E402


def read_positions(path: Path) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rel, local = line.rsplit("\t", 1)
        out.setdefault(rel, set()).add(int(local))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Pozisyondan holdout alt kumesi")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--positions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=64_000_000)
    ap.add_argument("--manifest", type=Path)
    args = ap.parse_args()

    per_shard = read_positions(args.positions)
    total_wanted = sum(len(v) for v in per_shard.values())
    writers: dict[Path, _ShardWriter] = {}
    vocab_size = fingerprint = None
    written_docs = 0
    written_tokens = 0
    seen_shards: set[str] = set()
    for path in sorted(args.corpus.rglob("*.btok")):
        rel = path.relative_to(args.corpus).as_posix()
        wanted = per_shard.get(rel)
        if wanted is None:
            continue
        seen_shards.add(rel)
        shard = load_shard(path)
        if vocab_size is None:
            vocab_size, fingerprint = shard.vocab_size, shard.fingerprint
        elif (shard.vocab_size, shard.fingerprint) != (vocab_size, fingerprint):
            raise SystemExit(f"karisik sozluk basligi: {path}")
        stratum = path.parent.relative_to(args.corpus)
        writer = writers.get(stratum)
        if writer is None:
            writer = _ShardWriter(args.out / stratum, vocab_size, fingerprint, args.max_tokens)
            writers[stratum] = writer
        for local, (start, end) in enumerate(shard.document_spans()):
            if local in wanted:
                tokens = np.asarray(shard.tokens[start:end])
                writer.add_document(tokens)
                written_docs += 1
                written_tokens += int(tokens.shape[0])
                wanted.discard(local)
        shard.close()
        if wanted:
            raise SystemExit(f"{rel}: {len(wanted)} pozisyon bulunamadi")

    missing = sorted(set(per_shard) - seen_shards)
    if missing:
        raise SystemExit(f"corpus'ta olmayan shard: {missing[:5]}")
    if written_docs != total_wanted:
        raise SystemExit(f"dokuman sayisi tutmuyor: {written_docs}/{total_wanted}")
    for writer in writers.values():
        writer.flush()
    manifest = {
        "corpus": str(args.corpus),
        "positions": str(args.positions),
        "positions_sha256": hashlib.sha256(args.positions.read_bytes()).hexdigest(),
        "vocab_size": vocab_size,
        "vocab_fingerprint": fingerprint,
        "documents": written_docs,
        "tokens": written_tokens,
        "note": "Holdout uyeligi V6 dokuman kimliklerinden konumla tasindi; token hash'i tasinmadi.",
    }
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
