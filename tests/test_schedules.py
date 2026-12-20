"""Scheduler ve progressive context testleri (cosine/linear/WSD + seq fazlari)."""

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from bozkurt.config import ModelConfig
from bozkurt.train import (
    SeqPhase,
    TrainSettings,
    _lr_at,
    build_seq_phases,
    parse_seq_schedule,
    train,
)


def make_settings(**overrides) -> TrainSettings:
    kwargs = dict(
        data_dir=Path("data"),
        output=Path("checkpoints/x.pt"),
        steps=100,
        learning_rate=1e-3,
        warmup_steps=10,
    )
    kwargs.update(overrides)
    return TrainSettings(**kwargs)


class LRScheduleTests(unittest.TestCase):
    def test_default_schedule_is_cosine(self) -> None:
        self.assertEqual(make_settings().lr_schedule, "cosine")

    def test_cosine_matches_reference_formula(self) -> None:
        settings = make_settings()
        for step in (0, 5, 9, 10, 50, 99):
            if step < settings.warmup_steps:
                expected = settings.learning_rate * (step + 1) / settings.warmup_steps
            else:
                progress = (step - settings.warmup_steps) / (
                    settings.steps - settings.warmup_steps)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                min_lr = settings.learning_rate * 0.1
                expected = min_lr + (settings.learning_rate - min_lr) * cosine
            self.assertAlmostEqual(_lr_at(step, settings), expected, places=12)

    def test_linear_boundaries(self) -> None:
        settings = make_settings(lr_schedule="linear")
        peak = settings.learning_rate
        min_lr = peak * settings.lr_min_ratio
        self.assertAlmostEqual(_lr_at(0, settings), peak / 10)
        self.assertAlmostEqual(_lr_at(9, settings), peak)   # warmup sonu
        self.assertAlmostEqual(_lr_at(10, settings), peak)  # decay basi
        self.assertAlmostEqual(_lr_at(99, settings), min_lr)  # son adim
        values = [_lr_at(step, settings) for step in range(10, 100)]
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(values, values[1:])))

    def test_wsd_boundaries(self) -> None:
        settings = make_settings(lr_schedule="wsd")
        peak = settings.learning_rate
        min_lr = peak * settings.lr_min_ratio
        warmup, decay_start = 2, 80
        self.assertAlmostEqual(_lr_at(0, settings), peak * 1 / warmup)
        self.assertAlmostEqual(_lr_at(warmup - 1, settings), peak)  # warmup sonu
        self.assertAlmostEqual(_lr_at(warmup, settings), peak)      # stable basi
        self.assertAlmostEqual(_lr_at(decay_start - 1, settings), peak)
        self.assertLess(_lr_at(decay_start, settings), peak)         # decay basi
        self.assertAlmostEqual(_lr_at(99, settings), min_lr)         # son adim
        # Decay fazi monoton azalir.
        values = [_lr_at(step, settings) for step in range(decay_start, 100)]
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(values, values[1:])))

    def test_wsd_exponential_and_linear_both_reach_min(self) -> None:
        for decay in ("exponential", "linear"):
            settings = make_settings(lr_schedule="wsd", wsd_decay=decay)
            self.assertAlmostEqual(
                _lr_at(99, settings), settings.learning_rate * settings.lr_min_ratio)

    def test_wsd_short_run(self) -> None:
        # 3 adimda warmup 0, decay son adimda tamamlanir.
        settings = make_settings(lr_schedule="wsd", steps=3, warmup_steps=0)
        self.assertAlmostEqual(_lr_at(2, settings), settings.learning_rate * 0.1)

    def test_unknown_schedule_raises(self) -> None:
        with self.assertRaises(ValueError):
            _lr_at(0, make_settings(lr_schedule="bogus"))


class SeqScheduleParsingTests(unittest.TestCase):
    def test_parse_valid(self) -> None:
        parsed = parse_seq_schedule(" 512:0.6, 1024:0.25 ,2048:0.15 ")
        self.assertEqual(parsed, ((512, 0.6), (1024, 0.25), (2048, 0.15)))

    def test_parse_rejects_bad_input(self) -> None:
        for text in ("", "512", "512:0.5,1024:0.2", "512:-0.5,1024:1.5",
                     "0:1.0", "512:0.5,512:0.5", "abc:1.0"):
            with self.assertRaises(ValueError, msg=text):
                parse_seq_schedule(text)

    def test_build_phases_constant_tokens(self) -> None:
        schedule = parse_seq_schedule("512:0.6,1024:0.25,2048:0.15")
        phases = build_seq_phases(100, schedule, base_batch_size=8)
        self.assertEqual([p.step_count for p in phases], [60, 25, 15])
        self.assertEqual([p.seq_len for p in phases], [512, 1024, 2048])
        # seq x2 -> batch /2: token/adim sabit.
        self.assertEqual([p.batch_size for p in phases], [8, 4, 2])
        self.assertEqual(phases[0].start_step, 1)
        self.assertEqual(phases[-1].end_step, 100)
        for previous, current in zip(phases, phases[1:]):
            self.assertEqual(previous.end_step + 1, current.start_step)
        total = sum(p.step_count * p.batch_size * p.seq_len for p in phases)
        self.assertEqual(total, 100 * 8 * 512)
        # Token oranlari birebir.
        for phase in phases:
            tokens = phase.step_count * phase.batch_size * phase.seq_len
            self.assertAlmostEqual(tokens / total, phase.token_fraction, places=12)

    def test_build_phases_constant_batch(self) -> None:
        schedule = parse_seq_schedule("512:0.6,1024:0.25,2048:0.15")
        phases = build_seq_phases(100, schedule, base_batch_size=8,
                                  batch_mode="constant-batch")
        self.assertEqual(sum(p.step_count for p in phases), 100)
        self.assertTrue(all(p.batch_size == 8 for p in phases))
        total = sum(p.step_count * p.batch_size * p.seq_len for p in phases)
        for phase in phases:
            tokens = phase.step_count * phase.batch_size * phase.seq_len
            self.assertLess(abs(tokens / total - phase.token_fraction), 0.02)

    def test_build_phases_tiny_run(self) -> None:
        schedule = parse_seq_schedule("8:0.6,16:0.25,32:0.15")
        phases = build_seq_phases(2, schedule, base_batch_size=2)
        self.assertEqual(sum(p.step_count for p in phases), 2)

    def test_phase_for_step_covers_plan(self) -> None:
        from bozkurt.train import _phase_index_for_step

        schedule = parse_seq_schedule("8:0.6,16:0.25,32:0.15")
        phases = build_seq_phases(8, schedule, base_batch_size=2)
        self.assertIsInstance(phases[0], SeqPhase)
        for step in range(1, 9):
            index = _phase_index_for_step(phases, step)
            self.assertLessEqual(phases[index].start_step, step)
            self.assertGreaterEqual(phases[index].end_step, step)


def write_btok(path: Path, tokens: list[int], vocab_size: int = 512,
               fingerprint: int = 7) -> None:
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


def context_settings(tmp: str, **overrides) -> TrainSettings:
    config = ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=512, max_seq_len=32,
    )
    kwargs = dict(
        data_dir=make_dataset(tmp),
        output=Path(tmp) / "model.pt",
        steps=8,
        model_config_override=config,
        batch_size=4,
        warmup_steps=1,
        eval_interval=4,
        eval_batches=1,
        checkpoint_interval=0,
        log_interval=2,
        device="cpu",
        precision="fp32",
        lr_schedule="wsd",
        seq_schedule="8:0.6,16:0.25,32:0.15",
        seq_eval_lengths=(8, 16, 32),
    )
    kwargs.update(overrides)
    return TrainSettings(**kwargs)


class ProgressiveContextTrainTests(unittest.TestCase):
    def test_seq_phases_drive_batchers_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = context_settings(tmp)
            output = train(settings)
            records = [
                json.loads(line)
                for line in output.with_suffix(".metrics.jsonl").read_text().splitlines()
            ]
            phase_events = [r for r in records if r["event"] == "seq_phase"]
            self.assertEqual([r["seq_len"] for r in phase_events], [16, 32])
            self.assertEqual([r["batch_size"] for r in phase_events], [2, 1])
            train_records = [r for r in records if r["event"] == "train"]
            self.assertEqual({r["seq_len"] for r in train_records}, {8, 16, 32})
            validation = [r for r in records if r["event"] == "validation"]
            self.assertEqual({r["validation_length"] for r in validation}, {8, 16, 32})
            self.assertTrue(any(r["event"] == "validation_mean" for r in records))
            payload = torch.load(output, weights_only=True)
            self.assertEqual(payload["step"], 8)
            self.assertEqual(payload["train_settings"]["lr_schedule"], "wsd")
            self.assertEqual(
                payload["train_settings"]["seq_schedule"], "8:0.6,16:0.25,32:0.15")
            # Son faz checkpoint'te kayitli.
            self.assertEqual(payload["train_settings"]["seq_phase_index"], 2)
            # Token butcesi seq'ten bagimsiz sabit (constant-tokens, tam bolunme).
            self.assertEqual(payload["tokens_processed"], 8 * 4 * 8)

    def test_seq_schedule_with_prefetch_switches_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = context_settings(tmp, prefetch_batches=2)
            output = train(settings)
            records = [
                json.loads(line)
                for line in output.with_suffix(".metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [r["seq_len"] for r in records if r["event"] == "seq_phase"], [16, 32])
            payload = torch.load(output, weights_only=True)
            self.assertEqual(payload["step"], 8)
            self.assertEqual(payload["tokens_processed"], 8 * 4 * 8)

    def test_seq_eval_lengths_with_fixed_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = context_settings(
                tmp, seq_schedule=None, seq_eval_lengths=(8, 16, 32),
                lr_schedule="linear",
            )
            output = train(settings)
            records = [
                json.loads(line)
                for line in output.with_suffix(".metrics.jsonl").read_text().splitlines()
            ]
            validation = [r for r in records if r["event"] == "validation"]
            self.assertEqual({r["validation_length"] for r in validation}, {8, 16, 32})

    def test_invalid_seq_schedule_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                train(context_settings(tmp, seq_schedule="8:0.5,16:0.2"))

    def test_invalid_wsd_fractions_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                train(context_settings(
                    tmp, seq_schedule=None, seq_eval_lengths=None,
                    wsd_warmup_frac=0.5, wsd_stable_frac=0.6,
                ))


if __name__ == "__main__":
    unittest.main()
