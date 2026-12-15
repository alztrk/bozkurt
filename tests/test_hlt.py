"""HLT (Hibrit Latent-Ternary) testleri: latent KV, ternary, preset, pencere maskesi."""

import unittest

import torch
from torch.nn import functional as F

from bozkurt.config import ModelConfig, get_hlt_config
from bozkurt.model.attention import _window_mask_mod
from bozkurt.model.ternary import TernaryLinear
from bozkurt.model.transformer import CausalTransformer


def tiny_hlt(**overrides) -> ModelConfig:
    kwargs = dict(
        d_model=64,
        n_layers=4,
        n_heads=4,
        ffn_dim=128,
        max_seq_len=64,
        rope_fraction=0.5,  # rope_dim = 8 (head_dim 16)
        n_kv_heads=2,
        attention_window_size=16,
        global_layer_interval=2,
        latent_kv_dim=32,
        latent_rope_dim=8,
    )
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


class TestHLTConfig(unittest.TestCase):
    def test_preset_fields(self) -> None:
        cfg = get_hlt_config("50m", ternary=True)
        self.assertEqual(cfg.n_kv_heads, 2)
        self.assertEqual(cfg.attention_window_size, 512)
        self.assertEqual(cfg.global_layer_interval, 3)
        self.assertEqual(cfg.latent_kv_dim, 128)
        self.assertEqual(cfg.latent_rope_dim, 32)
        self.assertTrue(cfg.ternary_weights)
        self.assertEqual(cfg.window_backend, "flex")
        # 13 katmanda interval=3: 4 global (latent), 9 pencere
        globals_ = [i for i in range(cfg.n_layers) if cfg.is_global_layer(i)]
        self.assertEqual(globals_, [2, 5, 8, 11])

    def test_latent_validation(self) -> None:
        with self.assertRaises(ValueError):
            tiny_hlt(latent_rope_dim=3)  # tek sayi
        with self.assertRaises(ValueError):
            tiny_hlt(latent_rope_dim=32)  # head_dim 16'yi asiyor
        with self.assertRaises(ValueError):
            tiny_hlt(latent_kv_dim=0)
        with self.assertRaises(ValueError):
            tiny_hlt(window_backend="yok")

    def test_parameter_count_meta(self) -> None:
        for cfg in (
            tiny_hlt(),
            tiny_hlt(ternary_weights=True),
            get_hlt_config("50m"),
            get_hlt_config("50m", ternary=True, window_backend="mask"),
        ):
            with torch.device("meta"):
                model = CausalTransformer(cfg)
            actual = sum(p.numel() for p in model.parameters())
            self.assertEqual(cfg.parameter_count, actual, msg=str(cfg))


class TestTernaryLinear(unittest.TestCase):
    def test_ste_gradient_flows(self) -> None:
        layer = TernaryLinear(4, 3)
        x = torch.randn(2, 4)
        loss = layer(x).sum()
        loss.backward()
        self.assertIsNotNone(layer.weight.grad)
        self.assertGreater(float(layer.weight.grad.abs().sum()), 0.0)

    def test_forward_uses_quantized_weights(self) -> None:
        layer = TernaryLinear(3, 2)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[0.9, -0.1, 0.05], [0.02, 0.5, -0.4]]))
        x = torch.tensor([[1.0, 2.0, -1.0]])
        expected = F.linear(x, layer.quantized_weight())
        torch.testing.assert_close(layer(x), expected)
        # nicemlenmemis fp yoldan farkli olmali
        self.assertFalse(torch.allclose(layer(x), F.linear(x, layer.weight)))


class TestHybridFP(unittest.TestCase):
    def test_preset_params_and_kv_pattern(self) -> None:
        from bozkurt.config import get_hybrid_fp_config

        cfg = get_hybrid_fp_config("50m")
        self.assertEqual(cfg.parameter_count, 47_789_568)
        self.assertIsNone(cfg.latent_kv_dim)
        with torch.device("meta"):
            model = CausalTransformer(cfg)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 47_789_568)
        kv = [model.blocks[i].attention.n_kv_heads for i in range(cfg.n_layers)]
        self.assertEqual(kv, [4, 4, 8, 4, 4, 8, 4, 4, 8, 4, 4, 8, 4])

    def test_preset_scales_with_model_family(self) -> None:
        from bozkurt.config import get_hybrid_fp_config

        for name, local_kv, global_kv in (("150m", 6, 12), ("500m", 10, 20), ("1b", 16, 32)):
            cfg = get_hybrid_fp_config(name)
            self.assertEqual(cfg.n_kv_heads, local_kv, msg=name)
            self.assertEqual(cfg.n_kv_heads_global, global_kv, msg=name)
            self.assertEqual(cfg.n_kv_heads_global, cfg.n_heads, msg=name)

    def test_v_up_uses_configured_scheme(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        model = CausalTransformer(tiny_hlt(ternary_weights=True, quant_scheme="asym2"))
        v_up = model.blocks[1].attention.v_up  # katman 1 global (latent)
        self.assertIsInstance(v_up, QuantizedLinear)
        self.assertEqual(v_up.scheme, "asym2")

    def test_forward_generate_and_validation(self) -> None:
        cfg = ModelConfig(
            d_model=64, n_layers=4, n_heads=4, ffn_dim=128, max_seq_len=64,
            n_kv_heads=2, n_kv_heads_global=4,
            attention_window_size=16, global_layer_interval=2,
        )
        with self.assertRaises(ValueError):
            ModelConfig(
                d_model=64, n_layers=4, n_heads=4, ffn_dim=128,
                n_kv_heads_global=3,
            )
        torch.manual_seed(0)
        model = CausalTransformer(cfg).eval()
        prompt = torch.randint(0, 64, (1, 5))
        generated = model.generate(prompt.clone(), max_new_tokens=5)
        seq = prompt.clone()
        with torch.no_grad():
            for _ in range(5):
                nxt = model(seq)[:, -1].argmax(dim=-1, keepdim=True)
                seq = torch.cat((seq, nxt), dim=1)
        self.assertTrue(torch.equal(generated, seq))


def tiny_sgf(**overrides) -> ModelConfig:
    kwargs = dict(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=128, vocab_size=512,
        max_seq_len=64, sgf_wells=16, sgf_window=16, sgf_anchor=8,
    )
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


class TestSGF(unittest.TestCase):
    def test_short_sequence_matches_full_attention(self) -> None:
        torch.manual_seed(0)
        sgf_model = CausalTransformer(tiny_sgf()).eval()
        plain = CausalTransformer(tiny_sgf(sgf_wells=0)).eval()
        plain.load_state_dict(sgf_model.state_dict())
        ids = torch.randint(0, 512, (1, 20))
        with torch.no_grad():
            out_sgf = sgf_model(ids)
            out_plain = plain(ids)
        torch.testing.assert_close(out_sgf, out_plain, atol=1e-5, rtol=1e-5)

    def test_long_input_stays_in_budget_and_generates(self) -> None:
        torch.manual_seed(0)
        model = CausalTransformer(tiny_sgf()).eval()
        prompt = torch.randint(0, 512, (1, 48))
        generated = model.generate(prompt.clone(), max_new_tokens=6)
        self.assertEqual(generated.shape, (1, 54))
        # Cache: kuyular budjette, sunulan uzunluk frame cap'inde.
        cache = None
        with torch.no_grad():
            for start in range(0, 48, 16):
                _, cache = model(prompt[:, start : start + 16],
                                 past_key_values=cache, use_cache=True)
        self.assertLessEqual(cache.length, 8 + 16 + 16)
        self.assertLessEqual(cache.layers[0][2].shape[2], 16)

    def test_sgf_and_latent_mutually_exclusive(self) -> None:
        with self.assertRaises(ValueError):
            tiny_sgf(latent_kv_dim=32)


class TestQuantSchemes(unittest.TestCase):
    def test_asym_lattice_values(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        layer = QuantizedLinear(4, 1, scheme="asym", ratio=0.2)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[0.10, -0.03, 0.90, -0.50]]))
        w = layer.weight.detach()
        alpha = w.abs().mean()
        q = layer.quantized_weight()[0]
        ratio = q / alpha
        self.assertAlmostEqual(float(q[0] / alpha), 0.0, places=5)  # 0.10/alpha<0.5 -> 0
        self.assertAlmostEqual(float(q[2] / alpha), round(0.90 / float(alpha)), places=5)
        # negatif taraf: 0.2 katlari
        neg_ratio = float(ratio[3]) / 0.2
        self.assertAlmostEqual(neg_ratio, round(neg_ratio), places=4)
        self.assertLess(float(q[3]), 0.0)

    def test_dual5_levels(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        layer = QuantizedLinear(5, 1, scheme="dual5", ratio=0.3)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[1.0, 0.28, 0.05, -0.35, -0.9]]))
        w = layer.weight.detach()
        alpha = w.abs().mean()
        levels = (layer.quantized_weight()[0] / alpha).tolist()
        for v in levels:
            self.assertTrue(any(abs(v - t) < 1e-5 for t in (-1.0, -0.3, 0.0, 0.3, 1.0)), msg=str(v))

    def test_asym2_separate_scales(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        layer = QuantizedLinear(3, 1, scheme="asym2", ratio=0.2)
        with torch.no_grad():
            # pozitifler kucuk (0.05), negatifler buyuk (-1.0): alpha- >> alpha+
            layer.weight.copy_(torch.tensor([[0.05, 0.05, -1.0]]))
        q = layer.quantized_weight()[0]
        # pozitifler alpha+ = 0.05 olcegiyle: 0.05 -> 1*alpha+ = 0.05 korunur
        self.assertAlmostEqual(float(q[0]), 0.05, places=5)
        # negatif: alpha- = 1.0, adim 0.2 -> -1.0 korunur
        self.assertAlmostEqual(float(q[2]), -1.0, places=5)
        # asym (tek olcek) ayni satirda pozitifi 0'a yuvarlardi:
        layer1 = QuantizedLinear(3, 1, scheme="asym", ratio=0.2)
        with torch.no_grad():
            layer1.weight.copy_(torch.tensor([[0.05, 0.05, -1.0]]))
        self.assertAlmostEqual(float(layer1.quantized_weight()[0, 0]), 0.0, places=5)

    def test_symmetric_grids_and_zero_rows(self) -> None:
        from bozkurt.model.ternary import quantize_weight

        row = torch.arange(-7, 8, dtype=torch.float32)
        w = torch.stack([row, -2 * row, torch.zeros_like(row)])
        for scheme, limit, step in (
            ("sym13", 6, row.abs().mean() / 3),
            ("sym15", 7, row.square().mean().sqrt() * 2.5 / 7),
        ):
            with self.subTest(scheme=scheme):
                q = quantize_weight(w, scheme)
                expected = (row / step).round().clamp(-limit, limit) * step
                torch.testing.assert_close(q[0], expected)
                torch.testing.assert_close(q[1], -2 * expected)
                torch.testing.assert_close(q[2], torch.zeros_like(row))
                self.assertTrue(torch.isfinite(q).all())

    def test_sym15_clips_outliers_and_preserves_ste(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        layer = QuantizedLinear(50, 1, scheme="sym15")
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[0, :2] = torch.tensor([5.0, -5.0])
        x = torch.eye(50)
        y = layer(x)
        torch.testing.assert_close(y[:2, 0], torch.tensor([2.5, -2.5]))
        y.sum().backward()
        torch.testing.assert_close(layer.weight.grad, torch.ones_like(layer.weight))

    def test_asym2_one_sided_rows(self) -> None:
        from bozkurt.model.ternary import quantize_weight

        w = torch.tensor([[1., 3.], [-1., -3.], [0., 0.], [-2., 0.]])
        expected = torch.tensor([[0., 4.], [-1., -3.], [0., 0.], [-2., 0.]])
        torch.testing.assert_close(quantize_weight(w, "asym2", 0.25), expected)

    def test_adapt_picks_best_candidate(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear, quantize_weight

        torch.manual_seed(0)
        layer = QuantizedLinear(64, 32, scheme="adapt", penalty=0.0)
        with torch.no_grad():
            layer.weight.copy_(torch.randn(32, 64))
        w = layer.weight.detach()
        q_adapt = layer.quantized_weight()
        mse_adapt = float(((w - q_adapt) ** 2).mean())
        for scheme in ("ternary", "sym13", "asym2"):
            q_other = quantize_weight(w, scheme, 0.3)
            self.assertLessEqual(mse_adapt, float(((w - q_other) ** 2).mean()) + 1e-12)

    def test_debias_zeroes_row_mean_error(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        torch.manual_seed(0)
        layer = QuantizedLinear(16, 4, scheme="asym", ratio=0.2, debias=True)
        with torch.no_grad():
            layer.weight.copy_(torch.randn(4, 16))
        w = layer.weight.detach()
        q = layer.quantized_weight()
        c = (w - q).mean(dim=1, keepdim=True)
        torch.testing.assert_close((q + c).mean(dim=1), w.mean(dim=1), atol=1e-6, rtol=0)
        x = torch.randn(3, 16)
        expected = torch.nn.functional.linear(x, q) + c.t() * x.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(layer(x), expected, atol=1e-5, rtol=1e-5)

    def test_ewgs_gradient_scaling(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear, quantize_weight

        torch.manual_seed(0)
        layer = QuantizedLinear(4, 2, scheme="ternary", ewgs=1.0)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor([[0.4, -0.1, 0.9, -0.2]] * 2))
        x = torch.ones(1, 4)
        loss = layer(x).sum()
        loss.backward()
        w = layer.weight.detach()
        alpha = w.abs().mean(dim=1, keepdim=True)
        q = quantize_weight(w, "ternary")
        err = (w - q) / alpha
        expected = (1.0 + torch.sign(torch.tensor(1.0)) * err).clamp(0.1, 3.0)
        # grad_out her elemanda 1 (x=1, sum) -> grad = factor
        torch.testing.assert_close(layer.weight.grad.float(), expected, atol=1e-5, rtol=1e-4)

    def test_learn_scale_gradient_flows(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        layer = QuantizedLinear(8, 4, scheme="sym13", learn_scale=True)
        loss = layer(torch.randn(2, 8)).sum()
        loss.backward()
        self.assertIsNotNone(layer.log_alpha.grad)
        self.assertTrue(torch.isfinite(layer.log_alpha.grad).all())
        self.assertGreater(float(layer.log_alpha.grad.abs().sum()), 0.0)
        with self.assertRaises(ValueError):
            QuantizedLinear(8, 4, scheme="asym2", learn_scale=True)

    def test_ternary_preset(self) -> None:
        from bozkurt.config import get_ternary_config

        cfg = get_ternary_config("50m")
        self.assertTrue(cfg.ternary_weights)
        self.assertEqual(cfg.quant_scheme, "asym2")
        self.assertTrue(cfg.subln)
        self.assertTrue(cfg.quant_debias)
        self.assertEqual(cfg.quant_ema, 0.9)
        self.assertEqual(cfg.quant_ewgs, 1.0)

    def test_anneal_t_zero_is_plain_linear(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        torch.manual_seed(0)
        layer = QuantizedLinear(8, 4, scheme="asym2", ratio=0.2)
        layer.anneal_t = 0.0
        x = torch.randn(2, 8)
        expected = torch.nn.functional.linear(x, layer.weight)
        torch.testing.assert_close(layer(x), expected, atol=1e-6, rtol=1e-5)

    def test_init_on_lattice_snaps_initial_draw(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        torch.manual_seed(7)
        plain = QuantizedLinear(16, 4, scheme="asym2", ratio=0.2)
        snapped_at_init = plain.quantized_weight().clone()
        torch.manual_seed(7)
        snapped = QuantizedLinear(16, 4, scheme="asym2", ratio=0.2, init_on_lattice=True)
        torch.testing.assert_close(snapped.weight.detach(), snapped_at_init, atol=1e-7, rtol=0)

    def test_scheme_validation(self) -> None:
        with self.assertRaises(ValueError):
            tiny_hlt(quant_scheme="yok")
        with self.assertRaises(ValueError):
            tiny_hlt(quant_ratio=1.5)
        with self.assertRaises(ValueError):
            tiny_hlt(quant_penalty=-0.1)
        with self.assertRaises(ValueError):
            tiny_hlt(quant_ema=1.0)
        with self.assertRaises(ValueError):
            tiny_hlt(quant_lr_scale=0.0)


class TestLatentForward(unittest.TestCase):
    def test_forward_backward_shapes(self) -> None:
        torch.manual_seed(0)
        model = CausalTransformer(tiny_hlt())
        ids = torch.randint(0, 64, (2, 20))
        loss = model(ids).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        attn = model.blocks[0].attention  # katman 0: pencere (normal yol)
        self.assertFalse(attn.latent_mode)
        attn_g = model.blocks[1].attention  # katman 1: global (latent yol)
        self.assertTrue(attn_g.latent_mode)
        for name in ("kv_down", "k_rope_proj", "k_up", "v_up"):
            proj = getattr(attn_g, name)
            self.assertIsNotNone(proj.weight.grad, msg=name)
            self.assertGreater(float(proj.weight.grad.abs().sum()), 0.0, msg=name)

    def test_subln_param_count_and_forward(self) -> None:
        cfg = tiny_hlt(subln=True, ternary_weights=True, quant_scheme="asym2")
        with torch.device("meta"):
            model = CausalTransformer(cfg)
        self.assertEqual(cfg.parameter_count, sum(p.numel() for p in model.parameters()))
        model = CausalTransformer(tiny_hlt(subln=True))
        out = model(torch.randint(0, 64, (2, 10)))
        self.assertEqual(out.shape, (2, 10, cfg.vocab_size))

    def test_quant_ema_buffer(self) -> None:
        from bozkurt.model.ternary import QuantizedLinear

        layer = QuantizedLinear(4, 2, scheme="asym2", ema=0.9)
        layer.train()
        before = layer.ema_weight.clone()
        with torch.no_grad():
            layer.weight.mul_(2.0)
        _ = layer(torch.randn(1, 4))
        # EMA artik forward'da degil, optimizer adiminda tek sefer guncellenir.
        self.assertTrue(torch.allclose(layer.ema_weight, before))
        layer.update_ema()
        # EMA agirliga dogru yaklasti ama agirligin kendisinden farkli kaldi
        self.assertFalse(torch.allclose(layer.ema_weight, before))
        self.assertFalse(torch.allclose(layer.ema_weight, layer.weight.detach()))

    def test_cache_equivalence(self) -> None:
        torch.manual_seed(0)
        model = CausalTransformer(tiny_hlt()).double().eval()
        ids = torch.randint(0, 64, (1, 12))
        with torch.no_grad():
            full = model(ids)
            cache = None
            pieces = []
            for t in range(ids.shape[1]):
                out, cache = model(ids[:, t : t + 1], past_key_values=cache, use_cache=True)
                pieces.append(out)
            cached = torch.cat(pieces, dim=1)
        torch.testing.assert_close(full, cached, rtol=1e-9, atol=1e-9)

    def test_generate_matches_greedy_nocache(self) -> None:
        torch.manual_seed(0)
        model = CausalTransformer(tiny_hlt()).eval()
        prompt = torch.randint(0, 64, (1, 5))
        generated = model.generate(prompt.clone(), max_new_tokens=6)
        # cachesiz greedy referans
        seq = prompt.clone()
        with torch.no_grad():
            for _ in range(6):
                nxt = model(seq)[:, -1].argmax(dim=-1, keepdim=True)
                seq = torch.cat((seq, nxt), dim=1)
        self.assertTrue(torch.equal(generated, seq))

    def test_ternary_model_forward_backward(self) -> None:
        torch.manual_seed(0)
        model = CausalTransformer(tiny_hlt(ternary_weights=True))
        ids = torch.randint(0, 64, (2, 16))
        loss = model(ids).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))


class TestWindowMaskMod(unittest.TestCase):
    def test_mask_mod_values(self) -> None:
        fn = _window_mask_mod(4)
        q = torch.tensor(5)
        kv_ok = torch.tensor(2)   # q-kv = 3 < 4
        kv_old = torch.tensor(1)  # q-kv = 4, pencere disi
        kv_future = torch.tensor(6)
        self.assertTrue(bool(fn(0, 0, q, kv_ok)))
        self.assertFalse(bool(fn(0, 0, q, kv_old)))
        self.assertFalse(bool(fn(0, 0, q, kv_future)))


if __name__ == "__main__":
    unittest.main()
