"""Indirme scripti yardimcilari testleri (ag erisimi yok)."""

import importlib.util
import tempfile
import unittest
from pathlib import Path


def load_module():
    path = Path(__file__).resolve().parent.parent / "scripts" / "download_corpus.py"
    spec = importlib.util.spec_from_file_location("download_corpus", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DownloadCorpusHelperTests(unittest.TestCase):
    def test_contains_keyword_case_insensitive(self) -> None:
        module = load_module()
        self.assertTrue(module.contains_keyword("Bir SAVAŞ hikâyesi", ["savaş"]))
        self.assertFalse(module.contains_keyword("günlük hava durumu", ["savaş"]))

    def test_registry_covers_all_lang_category_pairs(self) -> None:
        module = load_module()
        for lang in ("tr", "en"):
            for category in ("code", "math", "history", "culture", "general"):
                key = (lang, category)
                self.assertTrue(
                    key in module.REGISTRY or key in module.PENDING,
                    f"eksik: {key}",
                )

    def test_shard_writer_rollover(self) -> None:
        module = load_module()
        old_limit = module.SHARD_MAX_BYTES
        module.SHARD_MAX_BYTES = 20
        try:
            with tempfile.TemporaryDirectory() as tmp:
                writer = module.ShardWriter(Path(tmp))
                for index in range(5):
                    writer.add(f"kayit-{index}-" + "x" * 10)
                writer.flush()
                files = sorted(Path(tmp).glob("*.txt"))
                self.assertGreaterEqual(len(files), 2)
                self.assertEqual(writer.total_records, 5)
        finally:
            module.SHARD_MAX_BYTES = old_limit


if __name__ == "__main__":
    unittest.main()
