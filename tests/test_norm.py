"""RMSNorm testleri: bilinen degerler, olcek degismezligi, gradyan."""

import math
import unittest

import torch

from bozkurt.model.norm import RMSNorm


class RMSNormTests(unittest.TestCase):
    def test_known_values(self) -> None:
        norm = RMSNorm(2, eps=1e-12)
        out = norm(torch.tensor([[3.0, 4.0]]))
        rms = math.sqrt((9.0 + 16.0) / 2.0)
        expected = torch.tensor([[3.0 / rms, 4.0 / rms]])
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))

    def test_output_rms_is_one_without_weight_effect(self) -> None:
        norm = RMSNorm(8, eps=1e-12)
        x = torch.randn(4, 8)
        out = norm(x)
        rms = out.square().mean(dim=-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones(4), atol=1e-5))

    def test_scale_invariance(self) -> None:
        norm = RMSNorm(6)
        x = torch.randn(3, 6) * 5.0
        self.assertTrue(torch.allclose(norm(x), norm(x * 7.0), atol=1e-4))

    def test_no_mean_centering(self) -> None:
        # LayerNorm ortalamayi cikarir; RMSNorm cikarmaz. Sabit kaydirma ciktiyi degistirir.
        norm = RMSNorm(4)
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        shifted = norm(x + 10.0)
        self.assertFalse(torch.allclose(norm(x), shifted))

    def test_zero_input(self) -> None:
        norm = RMSNorm(4)
        out = norm(torch.zeros(2, 4))
        self.assertTrue(torch.equal(out, torch.zeros(2, 4)))

    def test_weight_and_gradient(self) -> None:
        norm = RMSNorm(4)
        x = torch.randn(2, 4, requires_grad=True)
        loss = norm(x).square().sum()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNotNone(norm.weight.grad)

    def test_upstream_weight_scales_output(self) -> None:
        norm = RMSNorm(3, eps=1e-12)
        with torch.no_grad():
            norm.weight.copy_(torch.tensor([1.0, 2.0, 3.0]))
        x = torch.tensor([[3.0, 4.0, 0.0]])
        rms = math.sqrt((9.0 + 16.0 + 0.0) / 3.0)
        expected = torch.tensor([[3.0 / rms * 1.0, 4.0 / rms * 2.0, 0.0]])
        self.assertTrue(torch.allclose(norm(x), expected, atol=1e-6))

    def test_invalid_args_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RMSNorm(0)
        with self.assertRaises(ValueError):
            RMSNorm(4, eps=0.0)


if __name__ == "__main__":
    unittest.main()
