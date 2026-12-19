"""Manifest tabanli mantiksal subset indeksi okuyucusu.

Fiziksel kopya yerine: master BTID havuzu + subset manifesti + aralik indeksi
(shard_id, start, len). Indeks `native/src/bin/subset_view.rs` tarafindan
`subset_view <master> <manifest.json> index <cikti_dizini>` ile uretilir.

Index bicimi:
- manifest.json: {"schema": "bozkurt.subset.index/1", "master": ...,
  "shards": [goreli yol...], "documents": N, "record_layout": ...}
- index.bin: N x (u32 LE shard_id, u32 LE start, u32 LE len)

Kullanim:
    index = load_index(dir)
    for shard_id, start, end in index.spans():
        ...
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RECORD_DTYPE = np.dtype([("shard", "<u4"), ("start", "<u4"), ("length", "<u4")])
SCHEMA = "bozkurt.subset.index/1"


@dataclass
class SubsetIndex:
    directory: Path
    manifest: dict
    records: np.ndarray  # (N,3) uint32

    def __len__(self) -> int:
        return int(self.records.shape[0])

    @property
    def shards(self) -> list[str]:
        return list(self.manifest.get("shards", []))

    def spans_for_shard(self, shard_id: int) -> list[tuple[int, int]]:
        selected = self.records[self.records[:, 0] == shard_id]
        return [(int(s), int(s + n)) for _, s, n in selected]

    def shard_tokens(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for shard_id, _start, length in self.records:
            out[int(shard_id)] = out.get(int(shard_id), 0) + int(length)
        return out


def load_index(directory: str | Path) -> SubsetIndex:
    directory = Path(directory)
    meta_path = directory / "index_manifest.json"
    if not meta_path.exists():
        meta_path = directory / "manifest.json"
    manifest = json.loads(meta_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"desteklenmeyen indeks semasi: {manifest.get('schema')}")
    raw = (directory / "index.bin").read_bytes()
    if len(raw) % 12 != 0:
        raise ValueError("index.bin boyutu 12'nin kati degil (bozuk)")
    records = np.frombuffer(raw, dtype="<u4").reshape(-1, 3)
    expected = int(manifest.get("documents", -1))
    if expected >= 0 and records.shape[0] != expected:
        raise ValueError(f"manifest {expected} dokuman diyor, indekste {records.shape[0]}")
    return SubsetIndex(directory=directory, manifest=manifest, records=records)


def write_index(directory: str | Path, manifest: dict, records: np.ndarray) -> Path:
    """Test/yeniden üretim için indeks yazar (atomik)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = np.asarray(records, dtype="<u4")
    if records.ndim != 2 or records.shape[1] != 3:
        raise ValueError("records (N,3) olmali")
    tmp = directory / "index.bin.tmp"
    tmp.write_bytes(records.tobytes())
    tmp.replace(directory / "index.bin")
    manifest = {**manifest, "schema": SCHEMA, "documents": int(records.shape[0])}
    meta_tmp = directory / "manifest.json.tmp"
    meta_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    meta_tmp.replace(directory / "manifest.json")
    return directory

