"""Faz 1 perf bayraklari: fused RMSNorm, RoPE cache, toplu NS, prefetch.

Hepsi varsayilan kapali; bu testler acikken sayisal esdegerligi dogrular.
"""

import tempfile
import unittest
from pathlib import Path

import torch

from bozkurt.model.norm import RMSNorm
from bozkurt.model.rope import RotaryEmbedding
from bozkurt.optimizer import HybridMuonAdamW
from tests.test_train import small_settings
from bozkurt.train import train


class FusedRMSNormTests(unittest.TestCase):
    def test_fused_matches_reference_fp32(self) -> None:
        torch.manual_seed(0)
        plain = RMSNorm(16)
        fused = RMSNorm(16, fused=True)
        fused.load_state_dict(plain.state_dict())
        x = torch.randn(3, 5, 16)
        self.assertTrue(torch.allclose(fused(x), plain(x), atol=1e-6))

    def test_fused_bf16_close(self) -> None:
        torch.manual_seed(0)
        plain = RMSNorm(16)
        fused = RMSNorm(16, fused=True)
        fused.load_state_dict(plain.state_dict())
        x = torch.randn(3, 5, 16).to(torch.bfloat16)
        diff = (fused(x).float() - plain(x).float()).abs().max()
        self.assertLess(float(diff), 0.02)


class RopeCacheTests(unittest.TestCase):
    def test_cached_tables_equal_and_shared(self) -> None:
        a = RotaryEmbedding(32, use_cache=True)
        b = RotaryEmbedding(32, use_cache=True)
        plain = RotaryEmbedding(32, use_cache=False)
        ca, sa = a.cos_sin(16, torch.device("cpu"), torch.float32)
        cb, sb = b.cos_sin(16, torch.device("cpu"), torch.float32)
        cp, sp = plain.cos_sin(16, torch.device("cpu"), torch.float32)
        self.assertIs(ca, cb)
        self.assertTrue(torch.equal(ca, cp))
        self.assertTrue(torch.equal(sa, sp))


class BatchedMuonTests(unittest.TestCase):
    def _run(self, batched: bool, steps: int = 12):
        torch.manual_seed(1)
        params = [torch.nn.Parameter(torch.randn(16, 8)) for _ in range(4)]
        params.append(torch.nn.Parameter(torch.randn(8, 16)))
        params.append(torch.nn.Parameter(torch.randn(8, 16)))
        vec = torch.nn.Parameter(torch.randn(8))
        opt = HybridMuonAdamW(
            [
                {"params": params, "use_muon": True, "lr": 0.05, "batched_ns": batched},
                {"params": [vec], "use_muon": False, "lr": 0.01},
            ],
            lr=0.01, weight_decay=0.01, ns_mode="cubic",
        )
        torch.manual_seed(2)
        grads = [torch.randn_like(p) for p in params]
        vec_grad = torch.randn_like(vec)
        for _ in range(steps):
            opt.zero_grad()
            for p, g in zip(params, grads):
                p.grad = g.clone()
            vec.grad = vec_grad.clone()
            opt.step()
            grads = [g * 0.9 + torch.randn_like(g) * 0.1 for g in grads]
        return [p.detach().clone() for p in params]

    def test_batched_matches_sequential(self) -> None:
        plain = self._run(False)
        batched = self._run(True)
        for a, b in zip(plain, batched):
            self.assertTrue(torch.allclose(a, b, atol=1e-5),
                            msg=f"maxdiff={(a-b).abs().max().item()}")


class PrefetchTests(unittest.TestCase):
    def test_prefetch_same_result_as_sequential(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            train(small_settings(tmp))
            plain = torch.load(Path(tmp) / "model.pt", weights_only=True)["model"]
        with tempfile.TemporaryDirectory() as tmp:
            train(small_settings(tmp, prefetch_batches=2))
            prefetched = torch.load(Path(tmp) / "model.pt", weights_only=True)["model"]
        for key in plain:
            self.assertTrue(torch.allclose(plain[key], prefetched[key], atol=1e-6),
                            msg=key)


class CompletionMaskTargetTests(unittest.TestCase):
    def test_masked_targets_match_ignore_index_semantics(self) -> None:
        from bozkurt.train import apply_completion_mask_targets

        torch.manual_seed(0)
        targets = torch.randint(0, 50, (2, 6))
        mask = torch.tensor([[1, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 1]], dtype=torch.bool)
        masked = apply_completion_mask_targets(targets, mask)
        self.assertTrue(torch.all(masked[~mask] == -100))
        self.assertTrue(torch.equal(masked[mask], targets[mask]))
        # ignore_index'li CE, maskeli ortalamanin aynisidir
        logits = torch.randn(12, 50)
        via_ignore = torch.nn.functional.cross_entropy(
            logits, masked.reshape(-1), ignore_index=-100, reduction="mean")
        per_token = torch.nn.functional.cross_entropy(
            logits, targets.reshape(-1), reduction="none")
        via_mask = (per_token * mask.reshape(-1).float()).sum() / mask.float().sum()
        self.assertTrue(torch.allclose(via_ignore, via_mask, atol=1e-6))


class ForeachAdamWTests(unittest.TestCase):
    def _run(self, foreach: bool, steps: int = 10):
        torch.manual_seed(3)
        params = [torch.nn.Parameter(torch.randn(8, 8)) for _ in range(3)]
        params.append(torch.nn.Parameter(torch.randn(8)))
        opt = HybridMuonAdamW(
            [{"params": params, "use_muon": False, "lr": 0.01,
              "adamw_foreach": foreach}],
            lr=0.01, weight_decay=0.01,
        )
        torch.manual_seed(4)
        grads = [torch.randn_like(p) for p in params]
        for _ in range(steps):
            opt.zero_grad()
            for p, g in zip(params, grads):
                p.grad = g.clone()
            opt.step()
        return [p.detach().clone() for p in params]

    def test_foreach_matches_sequential(self) -> None:
        # Foreach kernel yuvarlamasi adim basina ~1e-6 fark biriktirir
        # (10 adimda ~1e-4); bf16 autocast yuvarlamasinin cok altindadir.
        for a, b in zip(self._run(False), self._run(True)):
            self.assertTrue(torch.allclose(a, b, atol=2e-4),
                            msg=f"maxdiff={(a-b).abs().max().item()}")


class RopeCacheVariantsTests(unittest.TestCase):
    def test_dtype_and_offset_keys(self) -> None:
        rope = RotaryEmbedding(32, use_cache=True)
        c32, s32 = rope.cos_sin(8, torch.device("cpu"), torch.float32)
        cb, sb = rope.cos_sin(8, torch.device("cpu"), torch.bfloat16)
        self.assertEqual(cb.dtype, torch.bfloat16)
        self.assertTrue(torch.allclose(cb.float(), c32, atol=1e-2))
        c_full, _ = rope.cos_sin(12, torch.device("cpu"), torch.float32)
        c_off, _ = rope.cos_sin(4, torch.device("cpu"), torch.float32, position_offset=8)
        # offset'li tablo tam tablonun ilgili dilimiyle ayni degerleri tasir
        self.assertTrue(torch.equal(c_off[0, 0], c_full[0, 0, 8:12]))
        self.assertTrue(torch.equal(c32[0, 0], c_full[0, 0, :8]))


class CombinedFlagsTests(unittest.TestCase):
    def test_all_perf_flags_together(self) -> None:
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as tmp:
            base = small_settings(tmp, optimizer_name="normuon", muon_ns="cubic")
            train(base)
            plain = torch.load(base.output, weights_only=True)["model"]
        with tempfile.TemporaryDirectory() as tmp:
            cfg = replace(small_settings(tmp).model_config_override,
                          fused_rms_norm=True, rope_cache=True)
            settings = small_settings(
                tmp, optimizer_name="normuon", muon_ns="cubic",
                model_config_override=cfg, muon_batched_ns=True,
                adamw_foreach=True, prefetch_batches=2,
            )
            train(settings)
            combined = torch.load(settings.output, weights_only=True)["model"]
        for key in plain:
            self.assertTrue(
                torch.allclose(plain[key], combined[key], atol=1e-4),
                msg=f"{key} maxdiff={(plain[key]-combined[key]).abs().max().item()}",
            )

    def test_prefetch_resume_matches_uninterrupted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = small_settings(tmp, steps=4, prefetch_batches=2)
            train(settings)
            uninterrupted = torch.load(settings.output, weights_only=True)["model"]
        with tempfile.TemporaryDirectory() as tmp:
            first = small_settings(tmp, steps=2, prefetch_batches=2)
            train(first)
            resumed = small_settings(
                tmp, steps=4, resume=first.output, prefetch_batches=2,
                metrics_path=Path(tmp) / "resume.metrics.jsonl",
            )
            resumed.data_dir = first.data_dir
            train(resumed)
            payload = torch.load(resumed.output, weights_only=True)
            self.assertEqual(payload["step"], 4)
            for key in uninterrupted:
                self.assertTrue(
                    torch.allclose(uninterrupted[key], payload["model"][key], atol=1e-6),
                    msg=f"{key} maxdiff={(uninterrupted[key]-payload['model'][key]).abs().max().item()}",
                )


class CheckpointMirrorTests(unittest.TestCase):
    def test_mirror_copy_and_checksum(self) -> None:
        from bozkurt.train import _sha256_file

        with tempfile.TemporaryDirectory() as tmp:
            mirror = Path(tmp) / "mirror"
            settings = small_settings(tmp, steps=2, checkpoint_interval=1,
                                      checkpoint_mirror_dir=mirror,
                                      checkpoint_mirror_keep=5)
            train(settings)
            copies = sorted(mirror.glob("model-step*.pt"))
            self.assertTrue(copies)
            for copy_path in copies:
                sidecar = copy_path.with_suffix(".pt.sha256")
                self.assertTrue(sidecar.exists())
                recorded = sidecar.read_text(encoding="utf-8").split()[0]
                self.assertEqual(recorded, _sha256_file(copy_path))

    def test_mirror_retention_keeps_newest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mirror = Path(tmp) / "mirror"
            settings = small_settings(tmp, steps=3, checkpoint_interval=1,
                                      checkpoint_mirror_dir=mirror,
                                      checkpoint_mirror_keep=2)
            train(settings)
            copies = sorted(mirror.glob("model-step*.pt"))
            self.assertEqual([c.name for c in copies],
                             ["model-step000002.pt", "model-step000003.pt"])

    def test_auto_resume_continues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            first = small_settings(tmp, steps=2)
            train(first)
            resumed = small_settings(tmp, steps=4, auto_resume=True,
                                     metrics_path=Path(tmp) / "auto.metrics.jsonl")
            resumed.data_dir = first.data_dir
            train(resumed)
            payload = torch.load(resumed.output, weights_only=True)
            self.assertEqual(payload["step"], 4)

    def test_auto_resume_from_mirror_when_output_lost(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mirror = Path(tmp) / "mirror"
            first = small_settings(tmp, steps=2, checkpoint_mirror_dir=mirror)
            train(first)
            first.output.unlink()  # birincil kayip senaryosu
            resumed = small_settings(
                tmp, steps=4, auto_resume=True, checkpoint_mirror_dir=mirror,
                metrics_path=Path(tmp) / "mirror-resume.metrics.jsonl")
            resumed.data_dir = first.data_dir
            train(resumed)
            payload = torch.load(resumed.output, weights_only=True)
            self.assertEqual(payload["step"], 4)

    def test_mirror_failure_is_loud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "blocker"
            blocker.write_text("not a dir", encoding="utf-8")
            settings = small_settings(tmp, steps=1,
                                      checkpoint_mirror_dir=blocker)
            with self.assertRaises(RuntimeError):
                train(settings)


if __name__ == "__main__":
    unittest.main()
