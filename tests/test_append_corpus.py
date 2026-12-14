"""append_corpus: filtrelenmis veriyi silmeden ustune ekleme testleri."""

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location(
    "append_corpus", ROOT / "scripts" / "append_corpus.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules["append_corpus"] = MODULE
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class TestAppendCorpus(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.src, self.dst = base / "src", base / "dst"
        self.src.mkdir()
        self.dst.mkdir()
        (self.src / "shard_00000.txt").write_text("yeni\n", encoding="utf-8")
        (self.dst / "shard_00000.txt").write_text("eski\n", encoding="utf-8")
        for path, lang in ((self.src, "tr"), (self.dst, "en")):
            with open(path / "language_manifest.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["shard", "record", "lang", "confidence"])
                w.writerow(["shard_00000.txt", 1, lang, 0.9])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_prefix_avoids_collision_and_extends_manifest(self) -> None:
        moved = MODULE.append_files(self.src, self.dst, "m2", ".txt")
        self.assertEqual([p.name for p in moved], ["m2_shard_00000.txt"])
        self.assertEqual((self.dst / "shard_00000.txt").read_text(encoding="utf-8"), "eski\n")
        added = MODULE.append_manifest(
            self.src / "language_manifest.csv", self.dst / "language_manifest.csv", "m2"
        )
        self.assertEqual(added, 1)
        with open(self.dst / "language_manifest.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["shard"] for r in rows],
                         ["shard_00000.txt", "m2_shard_00000.txt"])
        self.assertEqual(rows[1]["lang"], "tr")

    def test_missing_collision_fails(self) -> None:
        MODULE.append_files(self.src, self.dst, "m2", ".txt")
        with self.assertRaises(SystemExit):
            MODULE.append_files(self.src, self.dst, "m2", ".txt")

    def test_btok_mode_skips_manifest(self) -> None:
        (self.src / "shard_00000.btok").write_bytes(b"BTID")
        moved = MODULE.append_files(self.src, self.dst, "m2", ".btok")
        self.assertEqual([p.name for p in moved], ["m2_shard_00000.btok"])
        self.assertFalse((self.dst / "m2_language_manifest.csv").exists())


if __name__ == "__main__":
    unittest.main()
