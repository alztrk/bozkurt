"""Dikkat (MHA/GQA/hibrit) ve SwiGLU testleri."""

import unittest

import torch

from bozkurt.config import ModelConfig
from bozkurt.model.attention import SelfAttention
from bozkurt.model.ffn import SwiGLU


def small_config(**overrides) -> ModelConfig:
    kwargs = dict(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=300, max_seq_len=64,
    )
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


class SelfAttentionTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_output_shape(self) -> None:
        attn = SelfAttention(small_config())
        x = torch.randn(2, 6, 32)
        self.assertEqual(attn(x).shape, x.shape)

    def test_causality(self) -> None:
        attn = SelfAttention(small_config())
        x = torch.randn(1, 6, 32)
        changed = x.clone()
        changed[0, -1] += 10.0
        before, after = attn(x), attn(changed)
        self.assertTrue(torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(before[:, -1], after[:, -1], atol=1e-4))

    def test_gqa_shapes_and_causality(self) -> None:
        for n_kv in (1, 2):
            with self.subTest(n_kv_heads=n_kv):
                attn = SelfAttention(small_config(n_kv_heads=n_kv))
                self.assertEqual(attn.n_kv_heads, n_kv)
                x = torch.randn(2, 6, 32)
                changed = x.clone()
                changed[0, -1] += 10.0
                before, after = attn(x), attn(changed)
                self.assertEqual(before.shape, x.shape)
                self.assertTrue(
                    torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6)
                )

    def test_local_window_blocks_distant_influence(self) -> None:
        attn = SelfAttention(small_config(attention_window_size=2), layer_index=0)
        x = torch.randn(1, 6, 32)
        changed = x.clone()
        changed[0, 0] += 10.0
        before, after = attn(x), attn(changed)
        # Pencere=2: konum 5, konum 0'i gormez; konum 1 gorur.
        self.assertTrue(torch.allclose(before[:, 5], after[:, 5], atol=1e-6))
        self.assertFalse(torch.allclose(before[:, 1], after[:, 1], atol=1e-4))

    def test_global_layer_uses_full_attention_and_own_rope_base(self) -> None:
        config = small_config(
            attention_window_size=2, global_layer_interval=2,
            global_rope_base=1_000_000.0,
        )
        local = SelfAttention(config, layer_index=0)
        globe = SelfAttention(config, layer_index=1)
        self.assertEqual(local.window_size, 2)
        self.assertIsNone(globe.window_size)
        # Frekanslar farkli tabanla uretilmeli: ilk frekans disiplini (index 1)
        self.assertAlmostEqual(
            local.rotary.inverse_frequency[1].item(), 10000.0**-0.25, places=6
        )
        self.assertAlmostEqual(
            globe.rotary.inverse_frequency[1].item(), 1_000_000.0**-0.25, places=6
        )

    def test_qk_norm_shape_causality_and_effect(self) -> None:
        torch.manual_seed(1)
        plain = SelfAttention(small_config())
        torch.manual_seed(1)
        normed = SelfAttention(small_config(qk_norm=True))
        x = torch.randn(1, 6, 32)
        out_plain, out_normed = plain(x), normed(x)
        self.assertEqual(out_normed.shape, x.shape)
        self.assertFalse(torch.allclose(out_plain, out_normed, atol=1e-4))
        changed = x.clone()
        changed[0, -1] += 10.0
        self.assertTrue(
            torch.allclose(out_normed[:, :-1], normed(changed)[:, :-1], atol=1e-6)
        )

    def test_gated_attention_shape_and_effect(self) -> None:
        torch.manual_seed(1)
        plain = SelfAttention(small_config())
        torch.manual_seed(1)
        gated = SelfAttention(small_config(gated_attention=True))
        x = torch.randn(1, 6, 32)
        self.assertEqual(gated(x).shape, x.shape)
        self.assertFalse(torch.allclose(plain(x), gated(x), atol=1e-4))

    def test_partial_and_nope_rope_layers(self) -> None:
        config = small_config(rope_fraction=0.5, nope_layer_interval=2)
        first = SelfAttention(config, layer_index=0)
        second = SelfAttention(config, layer_index=1)
        self.assertEqual(first.rope_dim, 4)
        self.assertIsNotNone(first.rotary)
        self.assertEqual(second.rope_dim, 0)
        self.assertIsNone(second.rotary)
        self.assertEqual(second(torch.randn(1, 6, 32)).shape, (1, 6, 32))

    def test_gradient_finite(self) -> None:
        attn = SelfAttention(small_config(n_kv_heads=2))
        x = torch.randn(2, 6, 32, requires_grad=True)
        attn(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


class SwiGLUTests(unittest.TestCase):
    def test_output_shape(self) -> None:
        ffn = SwiGLU(small_config())
        x = torch.randn(3, 5, 32)
        self.assertEqual(ffn(x).shape, x.shape)

    def test_zero_gate_gives_zero_output(self) -> None:
        ffn = SwiGLU(small_config())
        with torch.no_grad():
            ffn.gate_up_proj.weight[: ffn.ffn_dim].zero_()
        x = torch.randn(2, 4, 32)
        self.assertTrue(torch.equal(ffn(x), torch.zeros(2, 4, 32)))

    def test_fused_matches_separate_and_old_checkpoint_loads(self) -> None:
        cfg = small_config()
        ffn = SwiGLU(cfg)
        gate_w = torch.randn_like(ffn.gate_up_proj.weight[: ffn.ffn_dim])
        up_w = torch.randn_like(ffn.gate_up_proj.weight[ffn.ffn_dim:])
        down_w = torch.randn_like(ffn.down_proj.weight)
        old_state = {
            "gate_proj.weight": gate_w.clone(),
            "up_proj.weight": up_w.clone(),
            "down_proj.weight": down_w.clone(),
        }
        ffn.load_state_dict(old_state)  # eski ayri format otomatik birlesmeli
        x = torch.randn(2, 4, 32)
        expected = torch.nn.functional.linear(
            torch.nn.functional.silu(torch.nn.functional.linear(x, gate_w))
            * torch.nn.functional.linear(x, up_w),
            down_w,
        )
        torch.testing.assert_close(ffn(x), expected, atol=1e-6, rtol=1e-5)

    def test_gradient_finite(self) -> None:
        ffn = SwiGLU(small_config())
        x = torch.randn(2, 4, 32, requires_grad=True)
        ffn(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


if __name__ == "__main__":
    unittest.main()
