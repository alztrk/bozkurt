"""Manifest tabanlı subset indeksi okuyucu testleri."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bozkurt.dataset.subset_index import RECORD_DTYPE, load_index, write_index


def _records():
    return np.array([[0, 100, 40], [0, 500, 60], [2, 10, 25], [2, 80, 15]], dtype="<u4")


def test_roundtrip_and_spans(tmp_path):
    manifest = {"master": "data/tokenized_v6", "shards": ["tr/general/shard_00000.btok"]}
    write_index(tmp_path / "idx", manifest, _records())
    index = load_index(tmp_path / "idx")
    assert len(index) == 4
    assert index.spans_for_shard(0) == [(100, 140), (500, 560)]
    assert index.spans_for_shard(1) == []
    assert index.shard_tokens() == {0: 100, 2: 40}
    assert RECORD_DTYPE.itemsize == 12


def test_corrupt_index_rejected(tmp_path):
    write_index(tmp_path / "idx", {"shards": []}, _records())
    (tmp_path / "idx" / "index.bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ValueError, match="12'nin kati"):
        load_index(tmp_path / "idx")


def test_manifest_count_mismatch_rejected(tmp_path):
    write_index(tmp_path / "idx", {"shards": []}, _records())
    manifest = tmp_path / "idx" / "manifest.json"
    import json
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["documents"] = 999
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        load_index(tmp_path / "idx")
