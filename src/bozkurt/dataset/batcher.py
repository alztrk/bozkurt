"""Pencere ornekleyici: stream (paketlenmis akis) ve document (tek dokuman) kipleri."""

import numpy as np
import torch

from bozkurt.dataset.btid import TokenShard
from bozkurt.dataset.vocab import BOS_ID


class TokenBatcher:
    def __init__(
        self,
        shards: list[TokenShard],
        sequence_length: int,
        batch_size: int,
        mode: str = "stream",
        seed: int = 0,
    ) -> None:
        if not shards:
            raise ValueError("shard listesi bos olamaz")
        if sequence_length < 1 or batch_size < 1:
            raise ValueError("sira/yigin boyutu pozitif olmali")
        if mode not in ("stream", "document"):
            raise ValueError("mod 'stream' veya 'document' olmali")
        self.shards = shards
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.mode = mode
        self._lengths = np.array([len(s) for s in shards], dtype=np.int64)
        if self._lengths.max() <= sequence_length:
            raise ValueError("hicbir shard bir pencereden uzun degil")
        self._document_pool: list[tuple[int, int, int]] | None = None
        if mode == "document":
            self._build_document_pool()
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def _build_document_pool(self) -> None:
        pool: list[tuple[int, int, int]] = []
        for shard_index, shard in enumerate(self.shards):
            for start, end in shard.document_spans():
                if end - start > self.sequence_length:
                    pool.append((shard_index, start, end))
        if not pool:
            raise ValueError("hicbir dokuman sequence_length'ten uzun degil")
        self._document_pool = pool

    def _sample_stream_window(self) -> np.ndarray:
        weights = self._lengths / self._lengths.sum()
        shard_index = int(self._rng.choice(len(self.shards), p=weights))
        shard = self.shards[shard_index]
        max_offset = len(shard) - self.sequence_length - 1
        offset = int(self._rng.integers(0, max_offset + 1))
        return np.asarray(
            shard.tokens[offset : offset + self.sequence_length + 1]
        ).copy()

    def _sample_document_window(self) -> np.ndarray:
        assert self._document_pool is not None
        index = int(self._rng.integers(0, len(self._document_pool)))
        shard_index, start, _end = self._document_pool[index]
        shard = self.shards[shard_index]
        window = np.asarray(
            shard.tokens[start : start + self.sequence_length + 1]
        ).copy()
        # Dokuman BOS ile baslar; pencere ilk seq+1 token oldugu icin guvenli.
        assert int(window[0]) == BOS_ID
        return window

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        windows = []
        for _ in range(self.batch_size):
            if self.mode == "stream":
                windows.append(self._sample_stream_window())
            else:
                windows.append(self._sample_document_window())
        stacked = np.stack(windows)
        inputs = torch.from_numpy(stacked[:, :-1].astype(np.int64))
        targets = torch.from_numpy(stacked[:, 1:].astype(np.int64))
        return inputs, targets
