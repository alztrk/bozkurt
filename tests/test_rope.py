"""RoPE testleri: frekanslar, konum 0'da kimlik, norm korunumu, göreli özellik."""

import math
import unittest

import torch

from bozkurt.model.rope import RotaryEmbedding


class RotaryEmbeddingTests(unittest.TestCase):
    def test_inverse_frequencies(self) -> None:
        rope = RotaryEmbedding(head_dim=4, base=10_000.0)
        expected = torch.tensor([10000.0**0.0, 10000.0**-0.5])
        self.assertTrue(torch.allclose(rope.inverse_frequency, expected))

    def test_position_zero_is_identity(self) -> None:
        rope = RotaryEmbedding(head_dim=8)
        cos, sin = rope.cos_sin(1, torch.device("cpu"), torch.float32)
        x = torch.randn(2, 3, 1, 8)
        self.assertTrue(torch.allclose(rope(x, cos, sin), x, atol=1e-6))

    def test_norm_is_preserved(self) -> None:
        rope = RotaryEmbedding(head_dim=16)
        cos, sin = rope.cos_sin(32, torch.device("cpu"), torch.float32)
        x = torch.randn(2, 4, 32, 16)
        out = rope(x, cos, sin)
        self.assertTrue(
            torch.allclose(x.norm(dim=-1), out.norm(dim=-1), atol=1e-5)
        )

    def test_relative_position_property(self) -> None:
        # <R_m q, R_n k> yalnizca (m - n) farkina baglidir.
        rope = RotaryEmbedding(head_dim=16)
        cos, sin = rope.cos_sin(128, torch.device("cpu"), torch.float32)
        torch.manual_seed(0)
        q_base = torch.randn(16)
        k_base = torch.randn(16)
        q = q_base.view(1, 1, 1, 16).expand(1, 1, 128, 16).contiguous()
        k = k_base.view(1, 1, 1, 16).expand(1, 1, 128, 16).contiguous()
        rq = rope(q, cos, sin)[0, 0]
        rk = rope(k, cos, sin)[0, 0]

        def dot(m: int, n: int) -> float:
            return (rq[m] * rk[n]).sum().item()

        self.assertAlmostEqual(dot(5, 2), dot(4, 1), places=5)
        self.assertAlmostEqual(dot(100, 97), dot(5, 2), places=5)
        # Fark degisirse sonuc da (genelde) degisir.
        self.assertNotAlmostEqual(dot(5, 2), dot(6, 2), places=3)

    def test_offset_matches_slice(self) -> None:
        rope = RotaryEmbedding(head_dim=8)
        cos_full, sin_full = rope.cos_sin(20, torch.device("cpu"), torch.float32)
        cos_off, sin_off = rope.cos_sin(
            5, torch.device("cpu"), torch.float32, position_offset=10
        )
        self.assertTrue(torch.allclose(cos_off, cos_full[:, :, 10:15]))
        self.assertTrue(torch.allclose(sin_off, sin_full[:, :, 10:15]))

    def test_shapes_and_broadcast(self) -> None:
        rope = RotaryEmbedding(head_dim=64)
        cos, sin = rope.cos_sin(16, torch.device("cpu"), torch.bfloat16)
        self.assertEqual(cos.shape, (1, 1, 16, 64))
        self.assertEqual(cos.dtype, torch.bfloat16)
        x = torch.randn(2, 8, 16, 64, dtype=torch.bfloat16)
        out = rope(x, cos, sin)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_known_rotation_angle(self) -> None:
        # head_dim=2, base ne olursa freq[0]=1: 1 radyanlik donus [1,0]'i [cos1, sin1]'e tasir.
        rope = RotaryEmbedding(head_dim=2)
        cos, sin = rope.cos_sin(2, torch.device("cpu"), torch.float32)
        x = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
        out = rope(x, cos, sin)
        self.assertTrue(math.isclose(out[0, 0, 1, 0].item(), math.cos(1.0), rel_tol=1e-5))
        self.assertTrue(math.isclose(out[0, 0, 1, 1].item(), math.sin(1.0), rel_tol=1e-5))

    def test_gradient_finite(self) -> None:
        rope = RotaryEmbedding(head_dim=8)
        cos, sin = rope.cos_sin(4, torch.device("cpu"), torch.float32)
        x = torch.randn(1, 2, 4, 8, requires_grad=True)
        rope(x, cos, sin).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_yarn_keeps_high_frequencies_and_scales_low(self) -> None:
        plain = RotaryEmbedding(head_dim=64, base=10_000.0)
        yarn = RotaryEmbedding(
            head_dim=64, base=10_000.0, scaling_factor=4.0,
            original_max_seq_len=1024,
        )
        p = plain.inverse_frequency
        y = yarn.inverse_frequency
        # En yuksek frekans (indeks 0) degismeden kalir.
        self.assertAlmostEqual(y[0].item(), p[0].item(), places=7)
        # En dusuk frekans belirgin bicimde enterpole edilir (1/4'e yakin).
        self.assertLess(y[-1].item(), 0.5 * p[-1].item())
        # Tum oranlar [1/4, 1] araliginda.
        ratios = y / p
        self.assertTrue((ratios >= 0.25 - 1e-6).all())
        self.assertTrue((ratios <= 1.0 + 1e-6).all())

    def test_yarn_attention_temperature_scale(self) -> None:
        yarn = RotaryEmbedding(
            head_dim=8, scaling_factor=4.0, original_max_seq_len=1024,
        )
        expected_scale = 0.1 * math.log(4.0) + 1.0
        cos, sin = yarn.cos_sin(1, torch.device("cpu"), torch.float32)
        # Konum 0'da cos=1 -> olcek dogrudan gorunur.
        self.assertAlmostEqual(cos[0, 0, 0, 0].item(), expected_scale, places=6)
        self.assertAlmostEqual(sin[0, 0, 0, 0].item(), 0.0, places=7)

    def test_yarn_requires_original_length(self) -> None:
        with self.assertRaises(ValueError):
            RotaryEmbedding(head_dim=8, scaling_factor=4.0)

    def test_invalid_args_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RotaryEmbedding(head_dim=7)
        with self.assertRaises(ValueError):
            RotaryEmbedding(head_dim=0)
        with self.assertRaises(ValueError):
            RotaryEmbedding(head_dim=8, base=1.0)
        rope = RotaryEmbedding(head_dim=8)
        with self.assertRaises(ValueError):
            rope.cos_sin(0, torch.device("cpu"), torch.float32)


if __name__ == "__main__":
    unittest.main()
