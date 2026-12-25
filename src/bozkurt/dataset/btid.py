"""BTID v2 shard okuyucusu (bkz. archive/docs/btid-format.md)."""

import gc
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np

from bozkurt.dataset.vocab import BOS_ID, EOS_ID, fnv1a64

HEADER = struct.Struct("<4sHHIQ")
HEADER_SIZE = HEADER.size  # 20
MAGIC = b"BTID"
VERSION = 2


def read_header(path: str | Path) -> tuple[int, int]:
    """(vocab_size, fingerprint) dondurur; bicim hatalarinda ValueError."""
    with open(path, "rb") as handle:
        head = handle.read(HEADER_SIZE)
    if len(head) < HEADER_SIZE:
        raise ValueError(f"BTID basligi kesik: {path}")
    magic, version, _reserved, vocab_size, fingerprint = HEADER.unpack(head)
    if magic != MAGIC:
        raise ValueError(f"BTID magic gecersiz: {path}")
    if version != VERSION:
        raise ValueError(f"desteklenmeyen BTID surumu {version}: {path}")
    return vocab_size, fingerprint


@dataclass(slots=True)
class TokenShard:
    path: Path
    tokens: np.memmap
    vocab_size: int
    fingerprint: int

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def close(self) -> None:
        """Memmap baglantisini birakir (Windows'ta dosya kilidini acar)."""
        self.tokens = np.empty(0, dtype="<u2")
        gc.collect()

    def document_spans(self) -> list[tuple[int, int]]:
        """BOS..EOS araliklari: [(baslangic, EOS sonrasi)] listesi."""
        starts = np.flatnonzero(self.tokens == BOS_ID)
        ends = np.flatnonzero(self.tokens == EOS_ID)
        if starts.shape[0] != ends.shape[0]:
            raise ValueError(f"BOS/EOS sayisi uyumsuz: {self.path}")
        return [
            (int(start), int(end) + 1)
            for start, end in zip(starts.tolist(), ends.tolist())
        ]


def load_shard(path: str | Path, expected_fingerprint: int | None = None) -> TokenShard:
    path = Path(path)
    vocab_size, fingerprint = read_header(path)
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise ValueError(
            f"sozluk parmak izi uyusmazligi: {path} "
            f"(dosyada {fingerprint}, beklenen {expected_fingerprint})"
        )
    file_size = path.stat().st_size
    if (file_size - HEADER_SIZE) % 2 != 0:
        raise ValueError(f"BTID token alani tek baytli (kesik): {path}")
    tokens = np.memmap(path, dtype="<u2", mode="r", offset=HEADER_SIZE)
    if tokens.size and int(tokens.max()) >= vocab_size:
        raise ValueError(f"shard token degeri sozluk disinda: {path}")
    return TokenShard(
        path=path, tokens=tokens, vocab_size=vocab_size, fingerprint=fingerprint
    )


def load_shards(directory: str | Path, expected_fingerprint: int | None = None) -> list[TokenShard]:
    """Dizin agacindaki tum .btok shard'larini (recursive) sirali yukler."""
    paths = sorted(Path(directory).rglob("*.btok"))
    return [load_shard(path, expected_fingerprint=expected_fingerprint) for path in paths]


def fingerprint_of_vocab(vocab_path: str | Path) -> int:
    return fnv1a64(Path(vocab_path).read_bytes())


T = TypeVar("T")


def split_train_validation(
    shards: list[T], validation_every: int = 20
) -> tuple[list[T], list[T]]:
    """Her katman (ust dizin) icinde her `validation_every` shard'dan sonuncusu
    dogrulamaya ayrilir (katman-bazli orantisalligi korur)."""
    groups: dict[Path, list[T]] = {}
    for shard in shards:
        path = getattr(shard, "path", None)
        key = path.parent if path is not None else Path()
        groups.setdefault(key, []).append(shard)
    train: list[T] = []
    validation: list[T] = []
    for group in groups.values():
        for i, shard in enumerate(group):
            (validation if (i + 1) % validation_every == 0 else train).append(shard)
    return train, validation
