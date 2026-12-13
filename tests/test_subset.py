"""Alt kume uretici testleri: ic ice olma, holdout ayrimi, manifest."""

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bozkurt.dataset import build_subset, load_shards


def write_btok(path: Path, tokens: list[int], vocab_size: int = 512, fingerprint: int = 7) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sHHIQ", b"BTID", 2, 0, vocab_size, fingerprint)
    path.write_bytes(header + np.asarray(tokens, dtype="<u2").tobytes())


def make_master(tmp: str) -> Path:
    master = Path(tmp) / "master"
    # tr/general: 10 dokuman (her biri 82 token), en/math: 10 dokuman
    for index in range(10):
        doc = [256] + list(range(300 + index, 380 + index)) + [257]
        write_btok(master / "tr" / "general" / f"shard_{index:05d}.btok", doc)
        doc_en = [256] + list(range(400 + index, 480 + index)) + [257]
        write_btok(master / "en" / "math" / f"shard_{index:05d}.btok", doc_en)
    return master


def collect_docs(root: Path) -> set[bytes]:
    docs: set[bytes] = set()
    for shard in load_shards(root):
        for start, end in shard.document_spans():
            docs.add(np.asarray(shard.tokens[start:end]).tobytes())
        shard.close()
    return docs


class SubsetBuilderTests(unittest.TestCase):
    def test_nested_subsets_and_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            master = make_master(tmp)
            small = build_subset(
                master, Path(tmp) / "subsets" / "50m", "50m", holdout_fraction=0.5
            )
            large = build_subset(
                master, Path(tmp) / "subsets" / "150m", "150m", holdout_fraction=0.5
            )
            self.assertLessEqual(small["unique_tokens"], large["unique_tokens"])
            self.assertGreater(small["holdout_tokens"], 0)
            small_docs = collect_docs(Path(tmp) / "subsets" / "50m")
            large_docs = collect_docs(Path(tmp) / "subsets" / "150m")
            holdout_docs = collect_docs(Path(tmp) / "subsets" / "holdout")
            # Ic ice: 50m'deki her dokuman 150m'de de var.
            self.assertTrue(small_docs.issubset(large_docs))
            # Holdout hicbir alt kumeyle kesismez.
            self.assertTrue(holdout_docs.isdisjoint(large_docs))

    def test_manifest_epoch_recommendation_capped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            master = make_master(tmp)
            manifest = build_subset(master, Path(tmp) / "out", "50m")
            self.assertEqual(manifest["recommended_epochs"], 4)  # tavan
            self.assertEqual(
                manifest["seen_tokens"],
                manifest["unique_tokens"] * manifest["recommended_epochs"],
            )
            self.assertIn("tr/general", manifest["strata"])
            self.assertIn("en/math", manifest["strata"])

    def test_unknown_size_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            master = make_master(tmp)
            with self.assertRaises(ValueError):
                build_subset(master, Path(tmp) / "out", "2b")


if __name__ == "__main__":
    unittest.main()
