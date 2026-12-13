"""Model boyutu ve yapilandirma testleri."""

import unittest

from bozkurt.config import (
    MODEL_SIZES,
    ModelConfig,
    get_model_config,
    nominal_parameter_count,
)


class ModelSizeTests(unittest.TestCase):
    def test_all_sizes_close_to_nominal(self) -> None:
        for name, config in MODEL_SIZES.items():
            with self.subTest(size=name):
                nominal = nominal_parameter_count(name)
                deviation = abs(config.parameter_count - nominal) / nominal
                self.assertLess(deviation, 0.02, f"{name}: {config.parameter_count:,}")
                self.assertEqual(config.head_dim, 64)

    def test_50m_matches_first_run_exactly(self) -> None:
        # Ilk kosudaki 50M modelin kesin parametre sayisi.
        self.assertEqual(get_model_config("50m").parameter_count, 50_148_864)

    def test_sizes_are_strictly_increasing(self) -> None:
        counts = [config.parameter_count for config in MODEL_SIZES.values()]
        self.assertEqual(counts, sorted(counts))
        self.assertEqual(len(set(counts)), len(counts))

    def test_ffn_ratio_is_uniform(self) -> None:
        for config in MODEL_SIZES.values():
            self.assertEqual(config.ffn_dim * 4, config.d_model * 11)

    def test_context_scales_with_size(self) -> None:
        expected = {
            "50m": 2048,
            "150m": 2048,
            "300m": 4096,
            "500m": 4096,
            "750m": 8192,
            "1b": 8192,
        }
        actual = {name: config.max_seq_len for name, config in MODEL_SIZES.items()}
        self.assertEqual(actual, expected)
        # Baglam parametre sayisina gore artar (azalmadan), hepsi 2'nin kuvveti.
        contexts = list(actual.values())
        self.assertEqual(contexts, sorted(contexts))
        for ctx in contexts:
            self.assertEqual(ctx & (ctx - 1), 0)

    def test_defaults_preserve_mha_and_full_attention(self) -> None:
        for config in MODEL_SIZES.values():
            self.assertEqual(config.effective_n_kv_heads, config.n_heads)
            self.assertTrue(all(config.is_global_layer(i) for i in range(config.n_layers)))
            self.assertTrue(all(config.layer_window_size(i) is None for i in range(3)))

    def test_gqa_parameter_count(self) -> None:
        # d=32, L=2, H=4, kv=1, head_dim=8, ffn=64, vocab=300
        # katman: QKV (4+2)*8*32=1536, cikis 1024, FFN 6144, normlar 64 -> 8768
        # toplam: 2*8768 + 300*32 + 32 = 27168
        config = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=64, n_kv_heads=1,
        )
        self.assertEqual(config.parameter_count, 27_168)

    def test_hybrid_layer_pattern(self) -> None:
        config = ModelConfig(
            d_model=512, n_layers=13, n_heads=8, ffn_dim=1408,
            attention_window_size=512, global_layer_interval=6,
            global_rope_base=1_000_000.0,
        )
        globals_seen = [i for i in range(13) if config.is_global_layer(i)]
        self.assertEqual(globals_seen, [5, 11])
        self.assertEqual(config.layer_window_size(0), 512)
        self.assertIsNone(config.layer_window_size(5))
        self.assertEqual(config.layer_rope_base(0), config.rope_base)
        self.assertEqual(config.layer_rope_base(5), 1_000_000.0)

    def test_hybrid_validation(self) -> None:
        base = dict(d_model=512, n_layers=2, n_heads=8, ffn_dim=1408)
        with self.assertRaises(ValueError):
            ModelConfig(**base, n_kv_heads=3)  # bolunemiyor
        with self.assertRaises(ValueError):
            ModelConfig(**base, attention_window_size=9999)  # > max_seq_len (varsayilan 2048)
        with self.assertRaises(ValueError):
            ModelConfig(**base, global_layer_interval=6)  # pencere yok
        with self.assertRaises(ValueError):
            ModelConfig(
                **base, attention_window_size=512, global_layer_interval=1,
            )
        with self.assertRaises(ValueError):
            ModelConfig(**base, global_rope_base=1.0)

    def test_stability_flags_parameter_counts(self) -> None:
        base = dict(d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
                    vocab_size=300, max_seq_len=64)
        self.assertEqual(ModelConfig(**base).parameter_count, 30_240)
        self.assertEqual(
            ModelConfig(**base, qk_norm=True).parameter_count, 30_272,
        )
        self.assertEqual(
            ModelConfig(**base, sandwich_norm=True).parameter_count, 30_368,
        )

    def test_yarn_config_validation_and_factor(self) -> None:
        config = ModelConfig(
            d_model=512, n_layers=2, n_heads=8, ffn_dim=1408,
            max_seq_len=4096, rope_scaling="yarn", original_max_seq_len=1024,
        )
        self.assertEqual(config.rope_scaling_factor, 4.0)
        self.assertEqual(ModelConfig(
            d_model=512, n_layers=2, n_heads=8, ffn_dim=1408,
        ).rope_scaling_factor, 1.0)
        base = dict(d_model=512, n_layers=2, n_heads=8, ffn_dim=1408)
        with self.assertRaises(ValueError):
            ModelConfig(**base, rope_scaling="yarn")  # orijinal uzunluk yok
        with self.assertRaises(ValueError):
            ModelConfig(
                **base, rope_scaling="yarn", original_max_seq_len=2048,
                max_seq_len=2048,
            )  # orijinal < hedef olmali

    def test_gated_attention_parameter_count(self) -> None:
        base = dict(d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
                    vocab_size=300, max_seq_len=64)
        # Kapi: katman basina d*n_heads = 128; iki katman = +256.
        self.assertEqual(
            ModelConfig(**base, gated_attention=True).parameter_count, 30_496,
        )

    def test_rope_pattern_fields(self) -> None:
        config = ModelConfig(
            d_model=32, n_layers=4, n_heads=4, ffn_dim=64,
            rope_fraction=0.5, nope_layer_interval=2,
        )
        self.assertEqual(config.layer_rope_dim(0), 4)  # head_dim 8'in yarisi
        self.assertEqual(config.layer_rope_dim(1), 0)  # NoPE katmani
        self.assertEqual(config.layer_rope_dim(2), 4)
        # Softcap ve rope_fraction parametre sayisini degistirmez.
        plain = ModelConfig(d_model=32, n_layers=2, n_heads=4, ffn_dim=64, vocab_size=300)
        fancy = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64, vocab_size=300,
            rope_fraction=0.5, final_logit_softcap=30.0,
        )
        self.assertEqual(plain.parameter_count, fancy.parameter_count)

    def test_rope_pattern_validation(self) -> None:
        base = dict(d_model=32, n_layers=2, n_heads=4, ffn_dim=64)
        with self.assertRaises(ValueError):
            ModelConfig(**base, rope_fraction=1.5)
        with self.assertRaises(ValueError):
            ModelConfig(**base, nope_layer_interval=1)
        with self.assertRaises(ValueError):
            ModelConfig(**base, final_logit_softcap=0.0)

    def test_mtp_depth_parameter_count(self) -> None:
        base = dict(d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
                    vocab_size=300, max_seq_len=64)
        # Baslik basina d^2 + d = 1056; iki baslik +2112 (baz 30240).
        self.assertEqual(
            ModelConfig(**base, mtp_depth=2).parameter_count, 32_352,
        )
        with self.assertRaises(ValueError):
            ModelConfig(**base, mtp_depth=9)

    def test_loop_count_effective_depth_and_params(self) -> None:
        base = dict(d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
                    vocab_size=300, max_seq_len=64)
        plain = ModelConfig(**base)
        looped = ModelConfig(**base, loop_count=4)
        self.assertEqual(looped.effective_n_layers, 8)
        # Parametre sayisi benzersiz bloklara gore: yineleme sayisi degistirmez.
        self.assertEqual(looped.parameter_count, plain.parameter_count)
        with self.assertRaises(ValueError):
            ModelConfig(**base, loop_count=0)

    def test_unknown_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            get_model_config("2b")

    def test_invalid_geometry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(d_model=100, n_layers=2, n_heads=3, ffn_dim=256)


if __name__ == "__main__":
    unittest.main()
