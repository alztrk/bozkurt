"""Model govdesi testleri: parametre sayimi, nedensellik, girdi dogrulama."""

import unittest

import torch

from bozkurt.config import MODEL_SIZES, ModelConfig, get_model_config
from bozkurt.model.transformer import CausalTransformer


def small_model() -> CausalTransformer:
    config = ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=300, max_seq_len=16,
    )
    return CausalTransformer(config)


class TransformerTests(unittest.TestCase):
    def test_parameter_counts_match_config_for_all_sizes(self) -> None:
        for name, config in MODEL_SIZES.items():
            with self.subTest(size=name), torch.device("meta"):
                model = CausalTransformer(config)
                self.assertEqual(model.parameter_count(), config.parameter_count)

    def test_forward_shape_and_finite(self) -> None:
        torch.manual_seed(0)
        model = small_model().eval()
        ids = torch.randint(0, 300, (2, 5))
        with torch.no_grad():
            logits = model(ids)
        self.assertEqual(logits.shape, (2, 5, 300))
        self.assertTrue(torch.isfinite(logits).all())

    def test_causality_end_to_end(self) -> None:
        torch.manual_seed(0)
        model = small_model().eval()
        ids = torch.randint(0, 300, (1, 6))
        changed = ids.clone()
        changed[0, -1] = (changed[0, -1] + 1) % 300
        with torch.no_grad():
            before = model(ids)
            after = model(changed)
        self.assertTrue(torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(before[:, -1], after[:, -1], atol=1e-4))

    def test_embedding_receives_gradient_from_output(self) -> None:
        # Paylasimli gom: hem girdi hem cikis yolundan gradyan almali.
        model = small_model()
        ids = torch.randint(0, 300, (2, 4))
        loss = model(ids).square().mean()
        loss.backward()
        grad = model.token_embedding.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_invalid_inputs_rejected(self) -> None:
        model = small_model()
        with self.assertRaises(ValueError):
            model(torch.randint(0, 300, (5,)))  # tek boyut
        with self.assertRaises(TypeError):
            model(torch.zeros(1, 4))  # float
        with self.assertRaises(ValueError):
            model(torch.empty(1, 0, dtype=torch.long))  # bos sira
        with self.assertRaises(ValueError):
            model(torch.randint(0, 300, (1, 17)))  # azami uzunluk asimi

    def test_flags_change_output_and_counts(self) -> None:
        base = dict(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16,
        )
        torch.manual_seed(0)
        plain = CausalTransformer(ModelConfig(**base)).eval()
        torch.manual_seed(0)
        flagged = CausalTransformer(
            ModelConfig(**base, sandwich_norm=True, scale_embedding_by_sqrt_d=True)
        ).eval()
        ids = torch.randint(0, 300, (1, 5))
        with torch.no_grad():
            out_plain, out_flag = plain(ids), flagged(ids)
        self.assertFalse(torch.allclose(out_plain, out_flag, atol=1e-4))
        # Parametre sayisi analitik formulle birebir (flag'ler modelde de var).
        with torch.device("meta"):
            flagged_meta = CausalTransformer(flagged.config)
        self.assertEqual(
            flagged_meta.parameter_count(), flagged.config.parameter_count
        )

    def test_default_config_is_50m(self) -> None:
        with torch.device("meta"):
            model = CausalTransformer()
        self.assertEqual(model.config, get_model_config("50m"))
        self.assertEqual(model.parameter_count(), 50_148_864)


if __name__ == "__main__":
    unittest.main()
