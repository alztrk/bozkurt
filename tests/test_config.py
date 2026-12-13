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

    def test_unknown_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            get_model_config("2b")

    def test_invalid_geometry_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ModelConfig(d_model=100, n_layers=2, n_heads=3, ffn_dim=256)


if __name__ == "__main__":
    unittest.main()
