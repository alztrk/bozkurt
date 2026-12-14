"""Egitim dongusu testleri: kisa kosu, resume, checkpoint icerigi."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from bozkurt.config import ModelConfig
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import (
    TrainSettings,
    chunked_cross_entropy,
    chunked_cross_entropy_from_hidden,
    train,
)


def write_btok(path: Path, tokens: list[int], vocab_size: int = 512, fingerprint: int = 7) -> None:
    header = struct.pack("<4sHHIQ", b"BTID", 2, 0, vocab_size, fingerprint)
    body = np.asarray(tokens, dtype="<u2").tobytes()
    path.write_bytes(header + body)


def make_dataset(tmp: str, shard_count: int = 3) -> Path:
    directory = Path(tmp) / "tokenized"
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for shard_index in range(shard_count):
        tokens: list[int] = []
        for _ in range(6):
            doc = rng.integers(260, 512, size=80).tolist()
            tokens += [256, *doc, 257]
        write_btok(directory / f"shard_{shard_index:05d}.btok", tokens)
    return directory


def small_settings(tmp: str, **overrides) -> TrainSettings:
    config = ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=512, max_seq_len=16,
    )
    kwargs = dict(
        data_dir=make_dataset(tmp),
        output=Path(tmp) / "model.pt",
        steps=3,
        model_config_override=config,
        batch_size=2,
        warmup_steps=1,
        eval_interval=2,
        eval_batches=2,
        checkpoint_interval=2,
        log_interval=1,
        device="cpu",
        precision="fp32",
    )
    kwargs.update(overrides)
    return TrainSettings(**kwargs)


class ChunkedCrossEntropyTests(unittest.TestCase):
    def test_matches_plain_cross_entropy(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(2, 33, 50, dtype=torch.bfloat16)
        targets = torch.randint(0, 50, (2, 33))
        chunked = chunked_cross_entropy(logits, targets, chunk_tokens=7)
        plain = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, 50), targets.reshape(-1)
        )
        self.assertTrue(torch.allclose(chunked, plain, atol=1e-5))

    def test_hidden_chunked_loss_matches_logits_loss(self) -> None:
        torch.manual_seed(0)
        config = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16,
        )
        model = CausalTransformer(config)
        ids = torch.randint(0, 300, (2, 6))
        targets = torch.randint(0, 300, (2, 6))
        logits = model(ids)
        plain = chunked_cross_entropy(logits, targets, chunk_tokens=5)
        hidden = model.hidden_states(ids)
        from_hidden = chunked_cross_entropy_from_hidden(
            hidden, model.token_embedding.weight, targets, chunk_tokens=5
        )
        self.assertTrue(torch.allclose(plain, from_hidden, atol=1e-5))


class TrainLoopTests(unittest.TestCase):
    def test_short_run_writes_checkpoint_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = train(small_settings(tmp))
            self.assertTrue(output.exists())
            payload = torch.load(output, weights_only=True)
            self.assertEqual(payload["step"], 3)
            self.assertGreater(payload["tokens_processed"], 0)
            metrics_path = output.with_suffix(".metrics.jsonl")
            records = [json.loads(line) for line in metrics_path.read_text().splitlines()]
            events = [record["event"] for record in records]
            self.assertEqual(events[0], "run_start")
            self.assertIn("validation", events)
            self.assertIn("train", events)

    def test_resume_continues_from_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = small_settings(tmp, steps=2)
            train(settings)
            resumed = small_settings(
                tmp, steps=4, resume=settings.output,
                metrics_path=Path(tmp) / "resume.metrics.jsonl",
            )
            resumed.data_dir = settings.data_dir
            train(resumed)
            payload = torch.load(resumed.output, weights_only=True)
            self.assertEqual(payload["step"], 4)

    def test_batcher_rng_state_roundtrip(self) -> None:
        from bozkurt.dataset import TokenBatcher, load_shards

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = make_dataset(tmp)
            shards = load_shards(data_dir)
            batcher = TokenBatcher(shards, 16, 2, mode="stream", seed=17)
            batcher.next_batch()
            state = batcher._rng.bit_generator.state
            expected = batcher.next_batch()
            batcher._rng.bit_generator.state = state
            replayed = batcher.next_batch()
            self.assertTrue(torch.equal(expected[0], replayed[0]))
            self.assertTrue(torch.equal(expected[1], replayed[1]))
            for shard in shards:
                shard.close()
            del batcher, shards
            import gc

            gc.collect()

    def test_resume_rejects_fingerprint_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = small_settings(tmp, steps=2)
            train(settings)
            other_dir = Path(tmp) / "other"
            other_dir.mkdir()
            write_btok(other_dir / "shard_00000.btok", [256, *range(260, 500), 257], fingerprint=99)
            resumed = small_settings(
                tmp, steps=4, resume=settings.output, data_dir=other_dir,
                metrics_path=Path(tmp) / "resume2.metrics.jsonl",
            )
            raised = False
            try:
                train(resumed)
            except ValueError:
                raised = True
            self.assertTrue(raised)
            del resumed
            import gc

            gc.collect()

    def test_mtp_auxiliary_loss_smoke(self) -> None:
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as tmp:
            base = small_settings(tmp, steps=2)
            cfg = replace(base.model_config_override, mtp_depth=1)
            settings = small_settings(
                tmp, steps=2, model_config_override=cfg, mtp_weight=0.3,
            )
            settings.data_dir = base.data_dir
            train(settings)
            self.assertTrue(Path(settings.output).exists())
            payload = torch.load(settings.output, weights_only=True)
            self.assertTrue(
                any("mtp_heads" in k for k in payload["model"])
            )

    def test_fused_ce_path_with_fake_liger(self) -> None:
        import sys
        import types

        from torch.nn import functional as F

        def fake_fused(hidden, weight, labels):
            logits = F.linear(hidden, weight)
            return F.cross_entropy(logits.float(), labels)

        pkg = types.ModuleType("liger_kernel")
        transformers_pkg = types.ModuleType("liger_kernel.transformers")
        functional_mod = types.ModuleType("liger_kernel.transformers.functional")
        functional_mod.liger_fused_linear_cross_entropy = fake_fused
        transformers_pkg.functional = functional_mod
        pkg.transformers = transformers_pkg
        saved = {
            name: sys.modules.get(name)
            for name in ("liger_kernel", "liger_kernel.transformers", "liger_kernel.transformers.functional")
        }
        sys.modules["liger_kernel"] = pkg
        sys.modules["liger_kernel.transformers"] = transformers_pkg
        sys.modules["liger_kernel.transformers.functional"] = functional_mod
        try:
            with tempfile.TemporaryDirectory() as tmp:
                settings = small_settings(tmp, steps=2, fused_ce=True)
                train(settings)
                payload = torch.load(settings.output, weights_only=True)
                self.assertEqual(payload["step"], 2)
        finally:
            for name, previous in saved.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous

    def test_init_from_resets_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = small_settings(tmp, steps=2)
            train(settings)
            fresh = small_settings(
                tmp, steps=1, init_from=settings.output,
                metrics_path=Path(tmp) / "fresh.metrics.jsonl",
            )
            fresh.data_dir = settings.data_dir
            train(fresh)
            payload = torch.load(fresh.output, weights_only=True)
            self.assertEqual(payload["step"], 1)
            # Token sayaci init-from ile devralinir (2 adim * 2 batch * 16).
            self.assertGreater(payload["tokens_processed"], 32)


if __name__ == "__main__":
    unittest.main()
