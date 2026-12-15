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


if __name__ == "__main__":
    unittest.main()
