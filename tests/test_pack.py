"""Pack/unpack roundtrip testleri."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from bozkurt.dataset import load_shard
from tests.test_dataset import write_btok_file

import importlib.util


def load_script(name: str):
    path = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PackTests(unittest.TestCase):
    def test_roundtrip_preserves_tokens(self) -> None:
        pack_mod = load_script("pack_dataset")
        unpack_mod = load_script("unpack_dataset")
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "tokenized"
            source.mkdir()
            tokens = [256] + list(range(260, 900)) * 20 + [257]
            write_btok_file(source / "shard_00000.btok", tokens, 1024, 42)
            packed_dir = Path(tmp) / "packed"
            stats = pack_mod.pack_directory(source, packed_dir, level=6)
            self.assertGreater(stats["ratio"], 1.5)
            self.assertTrue((packed_dir / "shard_00000.btok.zz").exists())

            unpacked = Path(tmp) / "unpacked"
            unpack_mod.unpack_directory(packed_dir, unpacked)
            shard = load_shard(unpacked / "shard_00000.btok")
            self.assertEqual(np.asarray(shard.tokens).tolist(), tokens)
            shard.close()


if __name__ == "__main__":
    unittest.main()
