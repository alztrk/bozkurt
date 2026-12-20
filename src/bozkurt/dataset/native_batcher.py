"""NativeBatcher için Python eğitim köprüsü.

`bozkurt_native.NativeBatcher` (Rust, PyO3) batch'leri numpy int32 olarak
döndürür; eğitim döngüsü torch int64 bekler. Bu köprü tek dönüşümü yapar ve
mevcut `TokenBatcher` arayüzünü (`next_batch`, `_rng.bit_generator.state`)
taklit eder; böylece train.py'deki resume/checkpoint kodu değişmeden çalışır.

Native uzantı yoksa `available()` False döner ve eğitim Python yoluna düşer.
"""

from __future__ import annotations

import numpy as np
import torch

try:
    import bozkurt_native
except ImportError:  # uzanti derlenmemis olabilir
    bozkurt_native = None


def available() -> bool:
    return bozkurt_native is not None and hasattr(bozkurt_native, "NativeBatcher")


class _RngShim:
    """`_rng.bit_generator.state` erişimini native state_dict'e eşler."""

    def __init__(self, batcher: "NativeTokenBatcher") -> None:
        self._batcher = batcher

    @property
    def bit_generator(self) -> "_RngShim":
        return self

    @property
    def state(self) -> dict:
        return self._batcher._native.state_dict()

    @state.setter
    def state(self, value: dict) -> None:
        self._batcher._native.load_state_dict(value)


class NativeTokenBatcher:
    """`TokenBatcher` uyumlu, Rust çekirdekli batch üretici."""

    def __init__(self, shards, sequence_length: int, batch_size: int, mode: str = "stream",
                 seed: int = 0, prefetch: int = 0, **_ignored) -> None:
        if not available():
            raise RuntimeError(
                "bozkurt_native.NativeBatcher bulunamadi: "
                "cargo build --release --features python ve .pyd kopyasi gerekli")
        self._native = bozkurt_native.NativeBatcher(
            [str(s.path) for s in shards], sequence_length, batch_size, mode, seed, prefetch)
        self._rng = _RngShim(self)

    def next_batch(self):
        inputs, targets = self._native.next_batch()
        return (torch.from_numpy(np.asarray(inputs).astype(np.int64)),
                torch.from_numpy(np.asarray(targets).astype(np.int64)))
