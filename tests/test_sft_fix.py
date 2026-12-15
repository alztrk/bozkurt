"""SFT validation masking duzeltmesi + sentetik veri uretimi testleri."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from bozkurt.dataset.batcher import build_separator_sets, completion_starts
from bozkurt.train import _is_transient_mirror_dir

VOCAB_PATH = Path("data/tokenizer_16k_v2.vocab")


class CompletionStartsTests(unittest.TestCase):
    def test_colon_newline_variants(self) -> None:
        core = [10, 20, 30]
        newline_ids = {40, 41}   # ':\n' ve ':\n ' tokenlari
        colon_ids = {58, 32}     # ':' ve ' '
        cases = [
            # (sonrasiri, beklenen icerik baslangici)
            ([40, 99], 5),          # ':\n' tek token
            ([41, 99], 5),          # ':\n ' birlesik token
            ([58, 40, 99], 6),      # ':' + '\n' ayri
            ([58, 32, 40, 99], 7),  # ':' + ' ' + '\n'
            ([99], 4),              # ayracsiz (icerik dogrudan)
        ]
        for suffix, expected in cases:
            tokens = [1, 10, 20, 30, *suffix, 77]
            starts = completion_starts(tokens, core, newline_ids, colon_ids)
            self.assertEqual(starts, [expected], msg=str(suffix))

    def test_build_separator_sets(self) -> None:
        token_bytes = [b"a", b":", b":\n", b"\n ", b" ", b"Re", b":\nX"]
        newline_ids, colon_ids = build_separator_sets(token_bytes)
        self.assertEqual(newline_ids, {2, 3})
        self.assertEqual(colon_ids, {1, 32})


class TransientMirrorTests(unittest.TestCase):
    def test_transient_detection(self) -> None:
        self.assertTrue(_is_transient_mirror_dir(Path("/content/mirror")))
        self.assertFalse(_is_transient_mirror_dir(Path("/content/drive/mirror")))
        self.assertFalse(_is_transient_mirror_dir(Path("data/mirror")))


class SyntheticMathTests(unittest.TestCase):
    def test_generated_items_verify_and_dedup(self) -> None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        from gen_synthetic_math import eval_patterns, generate, verify_item

        banned = eval_patterns()
        for lang in ("tr", "en"):
            docs = generate(lang, 300, 42, set(), banned)
            self.assertEqual(len(docs), 300)
            self.assertEqual(len(set(docs)), 300)
            lowered = [d.lower() for d in docs]
            for pattern in banned:
                self.assertFalse(any(pattern.lower() in d for d in lowered),
                                 msg=f"kontaminasyon: {pattern!r}")


@unittest.skipUnless(VOCAB_PATH.exists(), "yerel vocab yok (CI'da atlanir)")
class MaskedValidationIntegrationTests(unittest.TestCase):
    def test_masked_validation_loss_decreases(self) -> None:
        from bozkurt.config import ModelConfig
        from bozkurt.dataset import Vocab, fingerprint_of_vocab
        from bozkurt.train import TrainSettings, train

        vocab = Vocab.load(VOCAB_PATH)
        fp = fingerprint_of_vocab(VOCAB_PATH)
        qa = [
            ("What is the capital of France?", "The capital of France is Paris."),
            ("What is 2 + 2?", "4"),
            ("Suyun kimyasal formulu nedir?", "H2O"),
            ("Bir hafta kac gundur?", "Yedi gundur."),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "tokenized"
            data_dir.mkdir(parents=True)
            for shard_index in range(3):
                tokens = []
                for _ in range(30):
                    for q, a in qa:
                        doc = f"### Instruction:\n{q}\n\n### Response:\n{a}"
                        tokens += vocab.encode_document(doc)
                header = struct.pack("<4sHHIQ", b"BTID", 2, 0, vocab.total_size, fp)
                body = np.asarray(tokens, dtype="<u2").tobytes()
                (data_dir / f"shard_{shard_index:05d}.btok").write_bytes(header + body)
            config = ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
                                 vocab_size=vocab.total_size, max_seq_len=128)
            settings = TrainSettings(
                data_dir=data_dir, output=Path(tmp) / "model.pt", steps=40,
                model_config_override=config, batch_size=8, sequence_length=64,
                learning_rate=3e-3, warmup_steps=5, eval_interval=10, eval_batches=4,
                checkpoint_interval=100000, device="cpu", precision="fp32",
                completion_only=True,
            )
            train(settings)
            rows = [json.loads(l) for l in
                    settings.output.with_suffix(".metrics.jsonl").read_text().splitlines()]
            vals = [r["validation_loss"] for r in rows if r["event"] == "validation"]
            self.assertGreaterEqual(len(vals), 3)
            self.assertLess(vals[-1], vals[0] * 0.8)


class LoopDetachTests(unittest.TestCase):
    def test_detach_between_passes_keeps_gradients(self) -> None:
        from bozkurt.config import ModelConfig
        from bozkurt.model.transformer import CausalTransformer

        cfg = ModelConfig(d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
                          vocab_size=512, max_seq_len=16, loop_count=2,
                          loop_detach_between=True)
        model = CausalTransformer(cfg)
        model.train()
        ids = torch.randint(0, 512, (2, 8))
        loss = model(ids).float().mean()
        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all())
        self.assertIsNotNone(model.token_embedding.weight.grad)
        self.assertGreater(float(model.token_embedding.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
