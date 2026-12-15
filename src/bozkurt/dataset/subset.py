"""Parametre boyutuna gore ic ice alt kumeler (bkz. docs/proje.md, corpus-plan).

Secim dokuman duzeyinde katmanli hash ile yapilir: her (dil, kategori)
katmaninda ayni hash esigi uygulanir. Boylece kucuk boyutun kumesi buyugunun
alt kumesi olur, her boyda dil/kategori oranlari korunur. Hash'in ilk %5'lik
dilimi global holdout'tur ve hicbir alt kumeye girmez.

Alt kumeler token kecesi (unique fraction) ile tanimlanir; gorunen token
butcesi Chinchilla orani (~20 token/parametre) ve en fazla 4 epoch ile
manifeste onerilir.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bozkurt.config import get_model_config
from bozkurt.dataset.btid import HEADER, load_shard

CATEGORY_SHARES = {
    "general": 0.40,
    "culture": 0.20,
    "history": 0.15,
    "code": 0.15,
    "math": 0.10,
}
SIZE_FRACTIONS = {
    "50m": 0.50,
    "150m": 0.75,
    "300m": 1.00,
    "500m": 1.00,
    "750m": 1.00,
    "1b": 1.00,
}
MAX_EPOCHS = 4
TOKENS_PER_PARAM = 20


def _stratum_of(path: Path, root: Path) -> tuple[str, str]:
    relative = path.relative_to(root)
    if len(relative.parts) >= 3:
        return relative.parts[0], relative.parts[1]
    return "und", "general"


def _hash_fraction(tokens: np.ndarray, salt: str) -> float:
    # C hizli digest: blake2b (python dongusuyle bayt bayt FNV cok yavas).
    data = salt.encode("utf-8") + np.asarray(tokens, dtype="<u2").tobytes()
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return (int.from_bytes(digest, "little") % 10000) / 10000.0


def _write_shard(path: Path, chunks: list[np.ndarray], vocab_size: int, fingerprint: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = HEADER.pack(b"BTID", 2, 0, vocab_size, fingerprint)
    body = np.concatenate(chunks).astype("<u2").tobytes() if chunks else b""
    path.write_bytes(header + body)


class _ShardWriter:
    def __init__(self, directory: Path, vocab_size: int, fingerprint: int, max_tokens: int) -> None:
        self.directory = directory
        self.vocab_size = vocab_size
        self.fingerprint = fingerprint
        self.max_tokens = max_tokens
        self.chunks: list[np.ndarray] = []
        self.tokens_buffered = 0
        self.index = 0
        self.documents = 0
        self.tokens = 0

    def add_document(self, tokens: np.ndarray) -> None:
        self.chunks.append(np.asarray(tokens, dtype="<u2").copy())
        self.tokens_buffered += int(tokens.shape[0])
        self.documents += 1
        self.tokens += int(tokens.shape[0])
        if self.tokens_buffered >= self.max_tokens:
            self.flush()

    def flush(self) -> None:
        if not self.chunks:
            return
        _write_shard(
            self.directory / f"shard_{self.index:05d}.btok",
            self.chunks,
            self.vocab_size,
            self.fingerprint,
        )
        self.index += 1
        self.chunks = []
        self.tokens_buffered = 0


def _pass1_worker(task):
    path_str, stratum, salt, holdout_fraction = task
    shard = load_shard(path_str)
    total = 0
    for start, end in shard.document_spans():
        tokens = np.asarray(shard.tokens[start:end])
        if _hash_fraction(tokens, salt) >= holdout_fraction:
            total += int(tokens.shape[0])
    result = (stratum, total, shard.vocab_size, shard.fingerprint)
    shard.close()
    return result


def _pass2_worker(task):
    path_str, salt, holdout_fraction, threshold = task
    shard = load_shard(path_str)
    sel_parts, sel_lens, hold_parts, hold_lens = [], [], [], []
    for start, end in shard.document_spans():
        tokens = np.asarray(shard.tokens[start:end])
        fraction = _hash_fraction(tokens, salt)
        if fraction < holdout_fraction:
            hold_parts.append(tokens.astype("<u2").tobytes())
            hold_lens.append(int(tokens.shape[0]))
        elif fraction < threshold:
            sel_parts.append(tokens.astype("<u2").tobytes())
            sel_lens.append(int(tokens.shape[0]))
    shard.close()
    return (b"".join(sel_parts), sel_lens, b"".join(hold_parts), hold_lens)


class _ParallelBuffer:
    """Dokuman sinirlarini koruyarak bayt tamponundan shard yazar (seri yol ile ayni bolme)."""

    def __init__(self, directory: Path, vocab_size: int, fingerprint: int, max_tokens: int) -> None:
        self.directory = directory
        self.vocab_size = vocab_size
        self.fingerprint = fingerprint
        self.max_tokens = max_tokens
        self.buf = bytearray()
        self.lens: deque[int] = deque()
        self.buffered_tokens = 0
        self.total_tokens = 0
        self.total_docs = 0
        self.index = 0

    def feed(self, data: bytes, doc_lens: list[int]) -> None:
        if not data:
            return
        self.buf.extend(data)
        self.lens.extend(doc_lens)
        fed = sum(doc_lens)
        self.buffered_tokens += fed
        self.total_tokens += fed
        self.total_docs += len(doc_lens)
        while self.buffered_tokens >= self.max_tokens and self.lens:
            acc = 0
            nbytes = 0
            while self.lens and acc < self.max_tokens:
                length = self.lens.popleft()
                acc += length
                nbytes += length * 2
            chunk = bytes(self.buf[:nbytes])
            del self.buf[:nbytes]
            self.buffered_tokens -= acc
            self._write(chunk)

    def _write(self, chunk: bytes) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        _write_shard(
            self.directory / f"shard_{self.index:05d}.btok",
            [np.frombuffer(chunk, dtype="<u2")],
            self.vocab_size,
            self.fingerprint,
        )
        self.index += 1

    def flush_rest(self) -> None:
        if self.buf:
            self._write(bytes(self.buf))
            self.buf.clear()
            self.lens.clear()
            self.buffered_tokens = 0


def build_subset(
    master_dir: str | Path,
    output_dir: str | Path,
    size_name: str,
    seed: int = 0,
    holdout_fraction: float = 0.05,
    shard_max_tokens: int = 2_000_000,
    workers: int = 1,
) -> dict:
    if size_name not in SIZE_FRACTIONS:
        raise ValueError(f"bilinmeyen boyut: {size_name} (secenekler: {sorted(SIZE_FRACTIONS)})")
    master = Path(master_dir)
    output = Path(output_dir)
    if output.resolve() == master.resolve():
        raise ValueError("cikti dizini master havuz ile ayni olamaz (temizlik veriyi siler)")
    shard_paths = sorted(master.rglob("*.btok"))
    if not shard_paths:
        raise ValueError(f"ana havuzda .btok yok: {master}")

    # Birinci gecis: katman basina havuz token sayisi (holdout haric).
    strata_paths: dict[tuple[str, str], list[Path]] = {}
    for path in shard_paths:
        strata_paths.setdefault(_stratum_of(path, master), []).append(path)

    vocab_size: int | None = None
    fingerprint: int | None = None
    pool_tokens: dict[tuple[str, str], int] = {}
    if workers > 1:
        tasks = []
        for stratum, paths in strata_paths.items():
            salt = f"{seed}:{stratum[0]}/{stratum[1]}"
            for path in paths:
                tasks.append((str(path), stratum, salt, holdout_fraction))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for stratum, total, vs, fp in pool.map(_pass1_worker, tasks, chunksize=16):
                if vocab_size is None:
                    vocab_size, fingerprint = vs, fp
                elif (vs, fp) != (vocab_size, fingerprint):
                    raise ValueError("havuzdaki shard'lar farkli sozluk kullaniyor")
                pool_tokens[stratum] = pool_tokens.get(stratum, 0) + total
    else:
        for stratum, paths in strata_paths.items():
            salt = f"{seed}:{stratum[0]}/{stratum[1]}"
            total = 0
            for path in paths:
                shard = load_shard(path)
                if vocab_size is None:
                    vocab_size, fingerprint = shard.vocab_size, shard.fingerprint
                elif (shard.vocab_size, shard.fingerprint) != (vocab_size, fingerprint):
                    shard.close()
                    raise ValueError("havuzdaki shard'lar farkli sozluk kullaniyor")
                for start, end in shard.document_spans():
                    tokens = np.asarray(shard.tokens[start:end])
                    if _hash_fraction(tokens, salt) >= holdout_fraction:
                        total += int(tokens.shape[0])
                shard.close()
            pool_tokens[stratum] = total

    assert vocab_size is not None and fingerprint is not None
    pool_total = sum(pool_tokens.values())
    unique_target_total = SIZE_FRACTIONS[size_name] * pool_total
    # Hedef paylar; havuzu yetersiz katmanlarin acigi headroom'u olana dagitilir.
    targets: dict[tuple[str, str], float] = {}
    for (lang, cat) in pool_tokens:
        share = CATEGORY_SHARES.get(cat, CATEGORY_SHARES["general"])
        targets[(lang, cat)] = (unique_target_total / 2.0) * share
    for _ in range(10):
        capped = {
            stratum: min(targets[stratum], float(pool_tokens[stratum]))
            for stratum in targets
        }
        leftover = unique_target_total - sum(capped.values())
        if leftover <= 1.0:
            break
        headroom = {
            stratum: pool_tokens[stratum] - capped[stratum]
            for stratum in targets
            if pool_tokens[stratum] > capped[stratum]
        }
        total_headroom = sum(headroom.values())
        if total_headroom <= 0:
            break
        for stratum, room in headroom.items():
            targets[stratum] += leftover * (room / total_headroom)
    inclusion: dict[tuple[str, str], float] = {
        stratum: min(1.0, targets[stratum] / max(1, pool_tokens[stratum]))
        for stratum in pool_tokens
    }

    # Atomik yazim: staging dizinlerine yazilir; basarida mevcut cikti/holdout
    # ile rename-swap edilir. Hata halinde mevcut saglam cikti korunur.
    _pid = os.getpid()
    staging_output = output.with_name(f".{output.name}.tmp-{_pid}")
    staging_holdout = output.parent / f".holdout.tmp-{_pid}"
    holdout_root = output.parent / "holdout"
    for stale_dir in (staging_output, staging_holdout):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)

    strata_stats: dict[str, dict] = {}
    holdout_tokens = 0

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for stratum, paths in strata_paths.items():
                salt = f"{seed}:{stratum[0]}/{stratum[1]}"
                threshold = holdout_fraction + inclusion[stratum] * (1.0 - holdout_fraction)
                sub_buf = _ParallelBuffer(
                    staging_output / stratum[0] / stratum[1], vocab_size, fingerprint, shard_max_tokens)
                hold_buf = _ParallelBuffer(
                    staging_holdout / stratum[0] / stratum[1],
                    vocab_size, fingerprint, shard_max_tokens)
                tasks = [(str(p), salt, holdout_fraction, threshold) for p in paths]
                for sel_bytes, sel_lens, hold_bytes, hold_lens in pool.map(
                        _pass2_worker, tasks, chunksize=8):
                    sub_buf.feed(sel_bytes, sel_lens)
                    hold_buf.feed(hold_bytes, hold_lens)
                sub_buf.flush_rest()
                hold_buf.flush_rest()
                holdout_tokens += hold_buf.total_tokens
                strata_stats[f"{stratum[0]}/{stratum[1]}"] = {
                    "pool_tokens": pool_tokens[stratum],
                    "unique_tokens": sub_buf.total_tokens,
                    "documents_included": sub_buf.total_docs,
                    "inclusion": inclusion[stratum],
                }
    else:
        writers: dict[tuple[str, str], _ShardWriter] = {}
        holdout_writers: dict[tuple[str, str], _ShardWriter] = {}

        def writer_for(store: dict, stratum: tuple[str, str], subdir: Path) -> _ShardWriter:
            if stratum not in store:
                store[stratum] = _ShardWriter(
                    subdir / stratum[0] / stratum[1], vocab_size, fingerprint, shard_max_tokens
                )
            return store[stratum]

        for stratum, paths in strata_paths.items():
            salt = f"{seed}:{stratum[0]}/{stratum[1]}"
            threshold = holdout_fraction + inclusion[stratum] * (1.0 - holdout_fraction)
            subset_writer = writer_for(writers, stratum, staging_output)
            holdout_writer = writer_for(holdout_writers, stratum, staging_holdout)
            included_docs = 0
            for path in paths:
                shard = load_shard(path)
                for start, end in shard.document_spans():
                    tokens = np.asarray(shard.tokens[start:end])
                    fraction = _hash_fraction(tokens, salt)
                    if fraction < holdout_fraction:
                        holdout_writer.add_document(tokens)
                        holdout_tokens += int(tokens.shape[0])
                    elif fraction < threshold:
                        subset_writer.add_document(tokens)
                        included_docs += 1
                shard.close()
            strata_stats[f"{stratum[0]}/{stratum[1]}"] = {
                "pool_tokens": pool_tokens[stratum],
                "unique_tokens": subset_writer.tokens,
                "documents_included": included_docs,
                "inclusion": inclusion[stratum],
            }
        for writer in writers.values():
            writer.flush()
        for writer in holdout_writers.values():
            writer.flush()

    unique_total = sum(int(s["unique_tokens"]) for s in strata_stats.values())
    nominal = get_model_config(size_name).parameter_count
    target_seen = TOKENS_PER_PARAM * nominal
    epochs = max(1, min(MAX_EPOCHS, math.ceil(target_seen / max(1, unique_total))))
    manifest = {
        "size": size_name,
        "seed": seed,
        "unique_fraction_of_pool": SIZE_FRACTIONS[size_name],
        "pool_tokens": pool_total,
        "unique_tokens": unique_total,
        "holdout_tokens": holdout_tokens,
        "recommended_epochs": epochs,
        "seen_tokens": unique_total * epochs,
        "tokens_per_parameter_seen": (unique_total * epochs) / nominal,
        "vocab_size": vocab_size,
        "vocab_fingerprint": fingerprint,
        "strata": strata_stats,
    }
    staging_output.mkdir(parents=True, exist_ok=True)
    (staging_output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def _swap(staging: Path, target: Path) -> None:
        staging.mkdir(parents=True, exist_ok=True)
        backup = target.with_name(f".{target.name}.old-{_pid}")
        if backup.exists():
            shutil.rmtree(backup)
        backed_up = False
        if target.exists():
            target.rename(backup)
            backed_up = True
        try:
            staging.rename(target)
        except BaseException:
            if backed_up:
                backup.rename(target)
            raise
        if backed_up:
            shutil.rmtree(backup, ignore_errors=True)

    _swap(staging_output, output)
    _swap(staging_holdout, holdout_root)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Boyut bazli alt kume uretimi.")
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", choices=sorted(SIZE_FRACTIONS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    manifest = build_subset(args.master, args.output, args.size, seed=args.seed,
                            workers=args.workers)
    print(
        f"size={manifest['size']} unique={manifest['unique_tokens']:,} "
        f"epochs={manifest['recommended_epochs']} manifest={args.output / 'manifest.json'}"
    )


if __name__ == "__main__":
    main()
