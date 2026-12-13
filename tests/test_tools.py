"""Evaluate/sample/benchmark araclari testleri."""

import math
import struct
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from bozkurt.benchmark import run_benchmark
from bozkurt.config import ModelConfig
from bozkurt.evaluate import evaluate_checkpoint
from bozkurt.model.transformer import CausalTransformer
from bozkurt.sample import decode_text, generate_sample
try:
    from tests.test_train import make_dataset, small_settings
except ImportError:  # Colab gibi kok dizinin sys.path'te olmadigi ortamlar
    from test_train import make_dataset, small_settings
from bozkurt.train import train


class DecodeTextTests(unittest.TestCase):
    def test_incomplete_trailing_char_dropped(self) -> None:
        data = "Ankara".encode("utf-8") + "İ".encode("utf-8")[:1]
        self.assertEqual(decode_text(data), "Ankara")

    def test_invalid_middle_raises(self) -> None:
        with self.assertRaises(UnicodeDecodeError):
            decode_text(b"a\xffb")


class EvaluateTests(unittest.TestCase):
    def test_evaluate_tiny_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = small_settings(tmp, steps=1, eval_interval=100)
            train(settings)
            results = evaluate_checkpoint(
                settings.output, settings.data_dir, [16],
                batches=2, batch_size=2, device_name="cpu", precision="fp32",
            )
            self.assertEqual(len(results), 1)
            row = results[0]
            self.assertTrue(math.isfinite(row["loss"]))
            self.assertAlmostEqual(row["perplexity"], math.exp(row["loss"]), places=6)
            self.assertGreaterEqual(row["token_accuracy"], 0.0)
            self.assertLessEqual(row["token_accuracy"], 1.0)


class SampleTests(unittest.TestCase):
    def test_generate_sample_contains_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vocab_path = Path(tmp) / "test.vocab"
            entries = [b"Ankara", b" learning"]
            raw = bytearray(b"BVOC") + struct.pack("<I", len(entries))
            for entry in entries:
                raw.append(len(entry))
                raw += entry
            vocab_path.write_bytes(bytes(raw))

            config = ModelConfig(
                d_model=32, n_layers=1, n_heads=4, ffn_dim=64,
                vocab_size=300, max_seq_len=64,
            )
            model = CausalTransformer(config)
            checkpoint = Path(tmp) / "model.pt"
            torch.save(
                {"model": model.state_dict(), "config": asdict(config),
                 "step": 0, "tokens_processed": 0},
                checkpoint,
            )
            text = generate_sample(
                checkpoint, vocab_path, "Ankara learning",
                max_new_tokens=4, device_name="cpu",
            )
            self.assertTrue(text.startswith("Ankara learning"))


class BenchmarkTests(unittest.TestCase):
    def test_tiny_benchmark_runs(self) -> None:
        result = run_benchmark(
            model_size="50m", steps=2, warmup=1, batch_size=1,
            sequence_length=16, device_name="cpu", seed=1,
        )
        self.assertEqual(result["tokens"], 2 * 1 * 16)
        self.assertGreater(result["tokens_per_second"], 0)
        self.assertTrue(math.isfinite(result["final_loss"]))


if __name__ == "__main__":
    unittest.main()
