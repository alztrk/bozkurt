"""Dataset paketi testleri: BTID okuma, sozluk, pencere ornekleme."""

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bozkurt.dataset import (
    TokenBatcher,
    Vocab,
    fnv1a64,
    load_shard,
    split_train_validation,
)


def write_vocab_file(path: Path, entries: list[bytes]) -> None:
    data = bytearray(b"BVOC")
    data += struct.pack("<I", len(entries))
    for entry in entries:
        data.append(len(entry))
        data += entry
    path.write_bytes(bytes(data))


def write_btok_file(path: Path, tokens: list[int], vocab_size: int, fingerprint: int) -> None:
    header = struct.pack("<4sHHIQ", b"BTID", 2, 0, vocab_size, fingerprint)
    body = np.asarray(tokens, dtype="<u2").tobytes()
    path.write_bytes(header + body)


class VocabTests(unittest.TestCase):
    def test_fnv1a64_known_vectors(self) -> None:
        self.assertEqual(fnv1a64(b""), 14695981039346656037)
        self.assertEqual(fnv1a64(b"a"), 0xAF63DC4C8601EC8C)

    def test_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.vocab"
            entries = [b"Ankara", b" learning", "Türkiye".encode("utf-8")]
            write_vocab_file(path, entries)
            vocab = Vocab.load(path)
            self.assertEqual(vocab.total_size, 263)
            ids = vocab.encode("Ankara learning Türkiye")
            self.assertEqual(ids[0], 260)
            self.assertEqual(vocab.decode_bytes(ids), "Ankara learning Türkiye".encode("utf-8"))


class BtidTests(unittest.TestCase):
    def test_load_and_spans(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "shard_00000.btok"
            write_btok_file(path, [256, 65, 66, 257, 256, 67, 257], 512, 12345)
            shard = load_shard(path, expected_fingerprint=12345)
            self.assertEqual(len(shard), 7)
            self.assertEqual(shard.document_spans(), [(0, 4), (4, 7)])
            with self.assertRaises(ValueError):
                load_shard(path, expected_fingerprint=999)
            shard.close()

    def test_bad_magic_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.btok"
            bad.write_bytes(b"XXXX" + b"\x00" * 16)
            with self.assertRaises(ValueError):
                load_shard(bad)
            short = Path(tmp) / "short.btok"
            short.write_bytes(b"BTID\x02\x00")
            with self.assertRaises(ValueError):
                load_shard(short)

    def test_split_every_20th(self) -> None:
        train, validation = split_train_validation(list(range(40)))
        self.assertEqual(validation, [19, 39])
        self.assertEqual(len(train), 38)


class BatcherTests(unittest.TestCase):
    def _make_shard(self, tmp: str, tokens: list[int]) -> object:
        path = Path(tmp) / "shard_00000.btok"
        write_btok_file(path, tokens, 512, 7)
        return load_shard(path)

    def test_stream_batch_shapes_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tokens = [256] + list(range(200)) + [257] + [256] + list(range(200, 400)) + [257]
            shard = self._make_shard(tmp, tokens)
            first = TokenBatcher([shard], 16, 4, mode="stream", seed=42)
            second = TokenBatcher([shard], 16, 4, mode="stream", seed=42)
            inputs1, targets1 = first.next_batch()
            inputs2, _ = second.next_batch()
            self.assertEqual(inputs1.shape, (4, 16))
            self.assertEqual(targets1.shape, (4, 16))
            self.assertTrue((inputs1 == inputs2).all())
            # Her satir shard icinde gercekten gecen bir dilim olmali (hedefler kaymis).
            shard_list = tokens
            for row in inputs1.tolist():
                found = any(
                    shard_list[i : i + 16] == row
                    for i in range(len(shard_list) - 15)
                )
                self.assertTrue(found)
            del first, second
            shard.close()

    def test_document_batch_starts_with_bos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tokens = (
                [256] + [10] * 60 + [257] + [256] + [20] * 60 + [257]
            )
            shard = self._make_shard(tmp, tokens)
            batcher = TokenBatcher([shard], 16, 8, mode="document", seed=1)
            inputs, _ = batcher.next_batch()
            self.assertTrue((inputs[:, 0] == 256).all())
            del batcher
            shard.close()

    def test_invalid_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shard = self._make_shard(tmp, [256] + list(range(50)) + [257])
            with self.assertRaises(ValueError):
                TokenBatcher([shard], 16, 2, mode="bogus")
            with self.assertRaises(ValueError):
                TokenBatcher([], 16, 2)
            with self.assertRaises(ValueError):
                TokenBatcher([shard], 16, 2, shard_weights=[-1.0])
            with self.assertRaises(ValueError):
                TokenBatcher([shard], 16, 2, shard_weights=[0.0])
            shard.close()

    def test_shard_weights_control_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first_path = Path(tmp) / "shard_a.btok"
            second_path = Path(tmp) / "shard_b.btok"
            write_btok_file(first_path, [256] + [11] * 200 + [257], 512, 7)
            write_btok_file(second_path, [256] + [22] * 200 + [257], 512, 7)
            first = load_shard(first_path)
            second = load_shard(second_path)
            batcher = TokenBatcher([first, second], 16, 4, mode="stream",
                                   seed=3, shard_weights=[1.0, 0.0])
            for _ in range(5):
                inputs, _ = batcher.next_batch()
                self.assertTrue((inputs == 11).any(dim=1).all())
            del batcher
            first.close()
            second.close()


class AuditTests(unittest.TestCase):
    def test_exact_duplicate_and_long_doc_counts(self) -> None:
        from bozkurt.dataset import audit_datasets

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            shared_doc = [256] + list(range(300, 380)) + [257]
            for index in range(20):
                if index == 19:
                    tokens = shared_doc + [256] + list(range(400, 460)) + [257]
                elif index == 0:
                    tokens = shared_doc
                else:
                    tokens = [256] + list(range(260, 300)) + [257]
                write_btok_file(directory / f"shard_{index:05d}.btok", tokens, 512, 7)
            summary = audit_datasets(directory, context_length=16)
            self.assertEqual(summary["train_documents"], 19)
            self.assertEqual(summary["validation_documents"], 2)
            self.assertEqual(summary["exact_duplicate_validation_documents"], 1)
            self.assertGreater(
                summary["train_documents_longer_than_context"], 0
            )


if __name__ == "__main__":
    unittest.main()
