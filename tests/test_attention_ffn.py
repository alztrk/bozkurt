"""Dikkat ve SwiGLU testleri: sekiller, nedensellik, gradyan."""

import unittest

import torch

from bozkurt.config import ModelConfig
from bozkurt.model.attention import SelfAttention
from bozkurt.model.ffn import SwiGLU
from bozkurt.model.rope import RotaryEmbedding


def small_config() -> ModelConfig:
    return ModelConfig(
        d_model=32, n_layers=1, n_heads=4, ffn_dim=64,
        vocab_size=300, max_seq_len=64,
    )


class SelfAttentionTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = small_config()
        self.attn = SelfAttention(self.config)
        self.rope = RotaryEmbedding(self.config.head_dim)
        self.cos, self.sin = self.rope.cos_sin(6, torch.device("cpu"), torch.float32)

    def test_output_shape(self) -> None:
        x = torch.randn(2, 6, 32)
        out = self.attn(x, self.cos, self.sin)
        self.assertEqual(out.shape, x.shape)

    def test_causality(self) -> None:
        x = torch.randn(1, 6, 32)
        changed = x.clone()
        changed[0, -1] += 10.0
        out_before = self.attn(x, self.cos, self.sin)
        out_after = self.attn(changed, self.cos, self.sin)
        # Son token degisikligi onceki konumlarin ciktisini etkilememeli.
        self.assertTrue(torch.allclose(out_before[:, :-1], out_after[:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(out_before[:, -1], out_after[:, -1], atol=1e-4))

    def test_first_token_change_propagates_forward(self) -> None:
        x = torch.randn(1, 6, 32)
        changed = x.clone()
        changed[0, 0] += 10.0
        out_before = self.attn(x, self.cos, self.sin)
        out_after = self.attn(changed, self.cos, self.sin)
        self.assertFalse(torch.allclose(out_before[:, 3], out_after[:, 3], atol=1e-4))

    def test_gradient_finite(self) -> None:
        x = torch.randn(2, 6, 32, requires_grad=True)
        self.attn(x, self.cos, self.sin).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


class SwiGLUTests(unittest.TestCase):
    def test_output_shape(self) -> None:
        ffn = SwiGLU(small_config())
        x = torch.randn(3, 5, 32)
        self.assertEqual(ffn(x).shape, x.shape)

    def test_zero_gate_gives_zero_output(self) -> None:
        ffn = SwiGLU(small_config())
        with torch.no_grad():
            ffn.gate_proj.weight.zero_()
        x = torch.randn(2, 4, 32)
        # silu(0)=0 oldugundan carpim sifir olur.
        self.assertTrue(torch.equal(ffn(x), torch.zeros(2, 4, 32)))

    def test_gradient_finite(self) -> None:
        ffn = SwiGLU(small_config())
        x = torch.randn(2, 4, 32, requires_grad=True)
        ffn(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
