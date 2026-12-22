"""Pencere ornekleyici: stream (paketlenmis akis) ve document (tek dokuman) kipleri."""

import numpy as np
import torch

from bozkurt.dataset.btid import TokenShard
from bozkurt.dataset.vocab import BOS_ID


def build_separator_sets(token_bytes: list[bytes]):
    """Ayrac token kimlik kumelerini kurar (marker sinir cozumu).

    newline_ids: baytlari yalnizca ':'/bosluk iceren ve en az bir '\\n' tasiyan
    tokenlar (orn. ':\\n', ':\\n ', '\\n '). colon_ids: ':' ve bosluk tokenlari.
    """
    import re

    newline_ids, colon_ids = set(), {32}
    for tid, raw in enumerate(token_bytes):
        if re.fullmatch(rb"[: ]*\n[: ]*", raw):
            newline_ids.add(tid)
        elif raw == b":":
            colon_ids.add(tid)
    return newline_ids, colon_ids


def completion_starts(tokens, core, newline_ids, colon_ids):
    """Cekirdek marker sonrasinda icerigin basladigi konumlari doner.

    Cekirdek (orn. '\\n\\n### Response' tokenlari) bulunur; ardindan ayrac
    tokenlari (':'/bosluk, ardindan tek bir '\\n' tasiyan token) atlanir.
    Boylece ':\\n', ':\\n ' gibi birlesmis tokenlara da dayaniklidir.
    """
    arr = np.asarray(tokens)
    core_arr = np.asarray(core, dtype=arr.dtype)
    starts = []
    n, m = arr.shape[0], core_arr.shape[0]
    if m == 0 or n < m:
        return starts
    heads = np.flatnonzero(arr[: n - m + 1] == core_arr[0])
    for pos in heads:
        if not np.array_equal(arr[pos:pos + m], core_arr):
            continue
        j = pos + m
        while j < n:
            tok = int(arr[j])
            if tok in newline_ids:
                j += 1
                break
            if tok in colon_ids:
                j += 1
                continue
            break
        starts.append(j)
    return starts


class TokenBatcher:
    def __init__(
        self,
        shards: list[TokenShard],
        sequence_length: int,
        batch_size: int,
        mode: str = "stream",
        seed: int = 0,
        response_marker: list[int] | None = None,
        separator_newline_ids: set[int] | None = None,
        separator_colon_ids: set[int] | None = None,
        shard_weights: list[float] | np.ndarray | None = None,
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
        # Shard agirliklari bir kez: kisa shard'lar (pencere sigmaz) dislanir.
        valid = self._lengths > sequence_length
        # Uniform pencere orneklemesi: agirlik gecerli pencere sayisiyla orantili.
        weights = np.where(valid, self._lengths - sequence_length, 0).astype(np.float64)
        if shard_weights is not None:
            # Dil/alan dengeleme: pencere sayisi agirligi ek carpanla olceklenir.
            extra = np.asarray(shard_weights, dtype=np.float64)
            if extra.shape != weights.shape:
                raise ValueError("shard_weights her shard icin tek deger olmali")
            if np.any(extra < 0) or not np.isfinite(extra).all():
                raise ValueError("shard_weights negatif veya sonlu olmayan deger iceremez")
            weights = weights * extra
        if weights.sum() <= 0:
            raise ValueError("shard agirliklari toplami pozitif olmali")
        self._weights = weights / weights.sum()
        self._max_offsets = np.where(valid, self._lengths - sequence_length - 1, 0)
        self._document_pool: list[tuple[int, int, int]] | None = None
        if response_marker is not None and mode != "stream":
            raise ValueError("response_marker yalniz stream modunda desteklenir")
        self._response_marker = list(response_marker) if response_marker else None
        self._separator_newline_ids = separator_newline_ids
        self._separator_colon_ids = separator_colon_ids
        self._completion_cache: dict[int, np.ndarray] = {}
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

    def _sample_stream_windows(self, count: int) -> list[np.ndarray]:
        """Toplu stream ornekleme: shard secimi ve offsetler vektorel cekilir."""
        indices = self._rng.choice(len(self.shards), size=count, p=self._weights)
        spans = self._max_offsets[indices] + 1
        offsets = (self._rng.random(count) * spans).astype(np.int64)
        width = self.sequence_length + 1
        return [
            np.asarray(self.shards[int(i)].tokens[s : s + width]).copy()
            for i, s in zip(indices, offsets)
        ]

    def _completion_array(self, shard_index: int) -> np.ndarray:
        """Shard icin 'tamamlama bolgesi' boolean dizisi (marker sonrasi tokenlar)."""
        cached = self._completion_cache.get(shard_index)
        if cached is not None:
            return cached
        shard = self.shards[shard_index]
        completion = np.zeros(len(shard), dtype=bool)
        robust = (self._separator_newline_ids is not None
                  and self._separator_colon_ids is not None)
        for start, end in shard.document_spans():
            segment = np.asarray(shard.tokens[start:end])
            if robust:
                starts = completion_starts(
                    segment, self._response_marker,
                    self._separator_newline_ids, self._separator_colon_ids)
                if starts:
                    completion[start + starts[0]:end] = True
                continue
            marker = np.asarray(self._response_marker, dtype=np.int64)
            if segment.shape[0] < marker.shape[0]:
                continue
            heads = np.flatnonzero(segment == marker[0])
            for pos in heads:
                if pos + marker.shape[0] <= segment.shape[0] and np.array_equal(
                    segment[pos:pos + marker.shape[0]], marker
                ):
                    completion[start + pos + marker.shape[0]:end] = True
                    break
        if not completion.any():
            raise ValueError(
                "completion-only: hicbir tamamlama bolgesi bulunamadi "
                "(ayrac tokenlari veriyle uyusmuyor olabilir - dogru "
                "tokenizer dosyasi --vocab ile verilmeli)"
            )
        self._completion_cache[shard_index] = completion
        return completion

    def _sample_stream_windows_masked(self, count: int):
        indices = self._rng.choice(len(self.shards), size=count, p=self._weights)
        spans = self._max_offsets[indices] + 1
        offsets = (self._rng.random(count) * spans).astype(np.int64)
        width = self.sequence_length + 1
        windows, masks = [], []
        for i, s in zip(indices, offsets):
            i, s = int(i), int(s)
            windows.append(np.asarray(self.shards[i].tokens[s:s + width]).copy())
            masks.append(self._completion_array(i)[s + 1:s + width].copy())
        return windows, masks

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

    def next_batch(self):
        """(inputs, targets) ya da marker aktifse (inputs, targets, completion_mask)."""
        if self.mode == "stream" and self._response_marker is not None:
            windows, masks = self._sample_stream_windows_masked(self.batch_size)
            stacked = np.stack(windows)
            inputs = torch.from_numpy(stacked[:, :-1].astype(np.int64))
            targets = torch.from_numpy(stacked[:, 1:].astype(np.int64))
            completion = torch.from_numpy(np.stack(masks))
            return inputs, targets, completion
        if self.mode == "stream":
            windows = self._sample_stream_windows(self.batch_size)
        else:
            windows = [self._sample_document_window() for _ in range(self.batch_size)]
        stacked = np.stack(windows)
        inputs = torch.from_numpy(stacked[:, :-1].astype(np.int64))
        targets = torch.from_numpy(stacked[:, 1:].astype(np.int64))
        return inputs, targets
