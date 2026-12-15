"""Veri denetimi: tam kopyalar, uzun dokuman sayilari, shingle yakin-kopya adaylari.

Shingle denetimi hafif bir taramadir: her dokumandan deterministik orneklenmis
13-token'lik dilimler alinir; validation dokumanlarinin bunlardan en az %80'i
egitim derleminde geciyorsa aday olarak raporlanir (kanit degil, inceleme listesi).
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bozkurt.dataset.btid import TokenShard, load_shards, split_train_validation


def _doc_tokens(shard: TokenShard, start: int, end: int) -> np.ndarray:
    return np.asarray(shard.tokens[start:end])


def audit_datasets(
    data_dir: str | Path,
    context_length: int = 4096,
    shingle_length: int = 13,
    samples_per_doc: int = 32,
    overlap_threshold: float = 0.8,
    min_unique_shingles: int = 16,
    seed: int = 0,
) -> dict:
    shards = load_shards(data_dir)
    if not shards:
        raise ValueError(f"veri dizininde .btok yok: {data_dir}")
    train_shards, validation_shards = split_train_validation(shards)
    if not validation_shards:
        validation_shards = [shards[-1]]
        train_shards = shards[:-1] or shards

    rng = np.random.default_rng(seed)
    # Hash'ler 64-bit int tutulur (tuple/digest overhead'i olmadan bellek dostu).
    train_hashes: set[int] = set()
    train_shingles: set[int] = set()
    stats = {
        "train_documents": 0,
        "validation_documents": 0,
        "exact_duplicate_validation_documents": 0,
        "train_documents_longer_than_context": 0,
        "validation_documents_longer_than_context": 0,
    }

    def sampled_shingles(tokens: np.ndarray) -> set[int]:
        if tokens.shape[0] < shingle_length:
            return set()
        count = min(samples_per_doc, tokens.shape[0] - shingle_length + 1)
        starts = rng.integers(0, tokens.shape[0] - shingle_length + 1, size=count)
        return {
            int.from_bytes(
                hashlib.blake2b(
                    tokens[s : s + shingle_length].tobytes(), digest_size=8
                ).digest(),
                "little",
            )
            for s in starts.tolist()
        }

    for shard in train_shards:
        for start, end in shard.document_spans():
            stats["train_documents"] += 1
            tokens = _doc_tokens(shard, start, end)
            if tokens.shape[0] > context_length:
                stats["train_documents_longer_than_context"] += 1
            train_hashes.add(
                int.from_bytes(hashlib.sha1(tokens.tobytes()).digest()[:8], "little")
            )
            train_shingles.update(sampled_shingles(tokens))

    candidates: list[dict] = []
    for shard in validation_shards:
        for doc_index, (start, end) in enumerate(shard.document_spans()):
            stats["validation_documents"] += 1
            tokens = _doc_tokens(shard, start, end)
            if tokens.shape[0] > context_length:
                stats["validation_documents_longer_than_context"] += 1
            doc_hash = int.from_bytes(hashlib.sha1(tokens.tobytes()).digest()[:8], "little")
            if doc_hash in train_hashes:
                stats["exact_duplicate_validation_documents"] += 1
                continue
            shingles = sampled_shingles(tokens)
            if len(shingles) < min_unique_shingles:
                continue
            overlap = len(shingles & train_shingles) / len(shingles)
            if overlap >= overlap_threshold:
                candidates.append(
                    {
                        "shard": shard.path.name,
                        "document_index": doc_index,
                        "overlap": overlap,
                        "unique_sampled_shingles": len(shingles),
                    }
                )
    stats["overlap_candidates"] = candidates
    stats["context_length"] = context_length
    for shard in shards:
        shard.close()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="BTID veri denetimi.")
    parser.add_argument("data", type=Path)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = audit_datasets(args.data, context_length=args.context_length)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
