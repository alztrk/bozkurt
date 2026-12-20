"""RG-LRU tarama (scan) algoritmalarinin dogruluk testleri (CPU, GPU gerektirmez).

Karsilastirmalar:
- ``parallel_scan`` / ``chunked_scan`` vs ``sequential_scan`` (sayisal esdegerlik),
- segment reset semantigi (elle parcaya bolme ile),
- durum tasima (parca parca isleme == tek seferde isleme),
- uzun dizi (T=4096) kararliligi, bos dizi / T=1 kenar durumlari,
- bf16 girdi, autograd gradyanlari ve chunk boyu degismezligi.
"""

import unittest

import torch

from bozkurt.model.scan import (
    associative_scan,
    chunked_scan,
    parallel_scan,
    sequential_scan,
)


def make_inputs(
    B: int = 2,
    T: int = 64,
    H: int = 3,
    D: int = 5,
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
    a_low: float = 0.05,
    a_high: float = 0.999,
):
    g = torch.Generator().manual_seed(seed)
    a = a_low + (a_high - a_low) * torch.rand(
        B, T, H, D, generator=g, dtype=dtype
    )
    b = torch.randn(B, T, H, D, generator=g, dtype=dtype)
    h0 = torch.randn(B, H, D, generator=g, dtype=dtype)
    return a, b, h0


class ScanEquivalenceTests(unittest.TestCase):
    def assert_max_diff(self, got, want, tol, msg=""):
        self.assertEqual(got.shape, want.shape, msg)
        diff = (got - want).abs().max().item()
        self.assertLessEqual(diff, tol, f"{msg}: max abs fark {diff:.3e} > {tol:.1e}")

    def test_parallel_matches_sequential_fp32(self):
        a, b, h0 = make_inputs()
        y_ref, h_ref = sequential_scan(a, b, h0)
        for name, fn in (("parallel", parallel_scan), ("assoc", associative_scan)):
            y, h = fn(a, b, h0)
            self.assert_max_diff(y, y_ref, 1e-4, f"{name} y")
            self.assert_max_diff(h, h_ref, 1e-4, f"{name} h")

    def test_parallel_matches_sequential_fp64(self):
        a, b, h0 = make_inputs(dtype=torch.float64)
        y_ref, h_ref = sequential_scan(a, b, h0)
        y, h = parallel_scan(a, b, h0)
        self.assert_max_diff(y, y_ref, 1e-12, "fp64 y")
        self.assert_max_diff(h, h_ref, 1e-12, "fp64 h")

    def test_chunked_matches_sequential(self):
        a, b, h0 = make_inputs(B=2, T=101, H=3, D=5)
        y_ref, h_ref = sequential_scan(a, b, h0)
        for chunk in (1, 2, 7, 16, 64, 128):
            y, h = chunked_scan(a, b, h0, chunk_size=chunk)
            self.assert_max_diff(y, y_ref, 1e-4, f"chunk={chunk} y")
            self.assert_max_diff(h, h_ref, 1e-4, f"chunk={chunk} h")

    def test_chunk_size_invariance(self):
        a, b, h0 = make_inputs(T=130)
        base_y, base_h = chunked_scan(a, b, h0, chunk_size=8)
        for chunk in (16, 32, 64, 4096):
            y, h = chunked_scan(a, b, h0, chunk_size=chunk)
            self.assert_max_diff(y, base_y, 1e-5, f"chunk={chunk} y")
            self.assert_max_diff(h, base_h, 1e-5, f"chunk={chunk} h")

    def test_a_broadcast_forms(self):
        B, T, H, D = 2, 33, 3, 4
        g = torch.Generator().manual_seed(1)
        a_full = 0.2 + 0.75 * torch.rand(B, T, H, D, generator=g)
        b = torch.randn(B, T, H, D, generator=g)
        h0 = torch.randn(B, H, D, generator=g)
        y_ref, h_ref = sequential_scan(a_full, b, h0)
        forms = {
            "scalar": (0.5, torch.full_like(a_full, 0.5)),
            "time": (a_full[0, :, 0, 0], a_full[0, :, 0, 0].view(1, T, 1, 1).expand_as(a_full)),
            "head": (a_full.mean(-1), a_full.mean(-1).unsqueeze(-1).expand_as(a_full)),
            "channel": (a_full[..., :1], a_full[..., :1].expand_as(a_full)),
        }
        for name, (a, a_expanded) in forms.items():
            ref_y, ref_h = sequential_scan(a_expanded, b, h0)
            for fn in (parallel_scan, chunked_scan):
                y, h = fn(a, b, h0)
                self.assert_max_diff(y, ref_y, 1e-5, f"{name} {fn.__name__} y")
                self.assert_max_diff(h, ref_h, 1e-5, f"{name} {fn.__name__} h")
        # tam a ile ayni sonuc
        self.assert_max_diff(y_ref, sequential_scan(a_full, b, h0)[0], 0.0)

    def test_sequential_matches_manual_recurrence(self):
        a, b, h0 = make_inputs(B=1, T=7, H=1, D=2)
        y, h = sequential_scan(a, b, h0)
        state = h0.clone()
        for t in range(7):
            state = a[:, t] * state + b[:, t]
            self.assert_max_diff(y[:, t], state, 0.0, f"t={t}")
        self.assert_max_diff(h, state, 0.0, "final")


class ScanSegmentTests(unittest.TestCase):
    def assert_max_diff(self, got, want, tol, msg=""):
        diff = (got - want).abs().max().item()
        self.assertLessEqual(diff, tol, f"{msg}: max abs fark {diff:.3e}")

    def _segment_reference(self, a, b, h0, starts):
        """Her segmenti sifir durumla tarayip birlestir (elle referans)."""
        B, T, H, D = b.shape
        y = torch.empty_like(b)
        state = h0.clone()
        bounds = list(starts) + [T]
        for i in range(len(starts)):
            s, e = bounds[i], bounds[i + 1]
            seg_y, state = sequential_scan(a[:, s:e], b[:, s:e])
            y[:, s:e] = seg_y
        return y, state

    def test_reset_positions_shared(self):
        a, b, h0 = make_inputs(B=2, T=40, H=2, D=3)
        starts = [0, 9, 23]
        y_ref, h_ref = self._segment_reference(a, b, h0, starts)
        for fn in (parallel_scan, chunked_scan):
            y, h = fn(a, b, h0, reset_indexes=starts)
            self.assert_max_diff(y, y_ref, 1e-4, f"{fn.__name__} y")
            self.assert_max_diff(h, h_ref, 1e-4, f"{fn.__name__} h")
        # int tensor ve (B, K) bicimi de ayni sonucu vermeli.
        idx = torch.tensor(starts)
        self.assert_max_diff(parallel_scan(a, b, h0, reset_indexes=idx)[0], y_ref, 1e-4)
        per_batch = torch.tensor([starts, starts])
        self.assert_max_diff(
            chunked_scan(a, b, h0, reset_indexes=per_batch)[0], y_ref, 1e-4
        )

    def test_reset_bool_mask_per_batch(self):
        a, b, h0 = make_inputs(B=2, T=25, H=2, D=3)
        mask = torch.zeros(2, 25, dtype=torch.bool)
        mask[0, [0, 7, 20]] = True
        mask[1, [0, 13]] = True
        y_ref = torch.empty_like(b)
        h_ref = torch.empty_like(h0)
        for i in range(2):
            starts = mask[i].nonzero().flatten().tolist()
            yi, hi = self._segment_reference(
                a[i : i + 1], b[i : i + 1], h0[i : i + 1], starts
            )
            y_ref[i : i + 1], h_ref[i : i + 1] = yi, hi
        for fn in (parallel_scan, chunked_scan):
            y, h = fn(a, b, h0, reset_indexes=mask)
            self.assert_max_diff(y, y_ref, 1e-4, f"{fn.__name__} y")
            self.assert_max_diff(h, h_ref, 1e-4, f"{fn.__name__} h")

    def test_reset_at_zero_matches_zero_state(self):
        a, b, _ = make_inputs(B=1, T=12, H=2, D=2)
        y_ref, h_ref = sequential_scan(a, b)
        for fn in (parallel_scan, chunked_scan):
            y, h = fn(a, b, h0=torch.randn(1, 2, 2), reset_indexes=[0])
            self.assert_max_diff(y, y_ref, 1e-5, f"{fn.__name__} y")
            self.assert_max_diff(h, h_ref, 1e-5, f"{fn.__name__} h")

    def test_zero_decay_is_reset(self):
        """a=0 tam sifirlama demektir: h_t = b_t (tum algoritmalar ayni)."""
        a, b, h0 = make_inputs(B=1, T=9, H=1, D=2)
        a[:, 4] = 0.0
        y_ref, h_ref = sequential_scan(a, b, h0)
        self.assert_max_diff(y_ref[:, 4], b[:, 4], 0.0, "a=0 -> b")
        for fn in (parallel_scan, chunked_scan):
            y, h = fn(a, b, h0)
            self.assert_max_diff(y, y_ref, 1e-5, f"{fn.__name__}")
            self.assert_max_diff(h, h_ref, 1e-5, f"{fn.__name__} h")


class ScanStateTests(unittest.TestCase):
    def assert_max_diff(self, got, want, tol, msg=""):
        diff = (got - want).abs().max().item()
        self.assertLessEqual(diff, tol, f"{msg}: max abs fark {diff:.3e}")

    def test_state_passing_matches_single_call(self):
        a, b, h0 = make_inputs(B=2, T=50, H=2, D=4)
        split = 19
        for fn in (sequential_scan, parallel_scan, chunked_scan):
            y_full, h_full = fn(a, b, h0)
            y1, h1 = fn(a[:, :split], b[:, :split], h0)
            y2, h2 = fn(a[:, split:], b[:, split:], h1)
            joined = torch.cat((y1, y2), dim=1)
            self.assert_max_diff(joined, y_full, 1e-4, f"{fn.__name__} y")
            self.assert_max_diff(h2, h_full, 1e-4, f"{fn.__name__} h")

    def test_state_passing_with_reset(self):
        a, b, h0 = make_inputs(B=1, T=30, H=1, D=3)
        split = 11
        mask = torch.zeros(1, 30, dtype=torch.bool)
        mask[0, [0, split, 21]] = True
        y_full, h_full = parallel_scan(a, b, h0, reset_indexes=mask)
        y1, h1 = parallel_scan(a[:, :split], b[:, :split], h0, reset_indexes=mask[:, :split])
        y2, h2 = parallel_scan(a[:, split:], b[:, split:], h1, reset_indexes=mask[:, split:])
        self.assert_max_diff(torch.cat((y1, y2), 1), y_full, 1e-4, "y")
        self.assert_max_diff(h2, h_full, 1e-4, "h")

    def test_h0_defaults_to_zero(self):
        a, b, _ = make_inputs(B=1, T=8, H=1, D=2)
        y_zero, h_zero = sequential_scan(a, b, torch.zeros(1, 1, 2))
        y, h = sequential_scan(a, b)
        self.assert_max_diff(y, y_zero, 0.0)
        self.assert_max_diff(h, h_zero, 0.0)


class ScanRobustnessTests(unittest.TestCase):
    def assert_max_diff(self, got, want, tol, msg=""):
        diff = (got - want).abs().max().item()
        self.assertLessEqual(diff, tol, f"{msg}: max abs fark {diff:.3e}")

    def test_long_sequence_stability(self):
        """T=4096: cok kucuk ve 1'e yakin decay'lerle tasma/NaN olmamali."""
        T = 4096
        g = torch.Generator().manual_seed(3)
        a = torch.rand(2, T, 2, 4, generator=g)
        # bazi kanallar cok kucuk (log'da cok negatif), bazilari 1'e yakin.
        a[..., 0] = 1e-6
        a[..., 1] = 0.9999
        b = torch.randn(2, T, 2, 4, generator=g)
        h0 = torch.randn(2, 2, 4, generator=g)
        y_ref, h_ref = sequential_scan(a, b, h0)
        for fn in (parallel_scan, chunked_scan):
            y, h = fn(a, b, h0, chunk_size=64) if fn is chunked_scan else fn(a, b, h0)
            self.assertTrue(torch.isfinite(y).all(), f"{fn.__name__} y NaN/Inf")
            self.assertTrue(torch.isfinite(h).all(), f"{fn.__name__} h NaN/Inf")
            self.assert_max_diff(y, y_ref, 1e-3, f"{fn.__name__} y")
            self.assert_max_diff(h, h_ref, 1e-3, f"{fn.__name__} h")

    def test_empty_sequence(self):
        a = torch.rand(2, 0, 3, 4)
        b = torch.randn(2, 0, 3, 4)
        h0 = torch.randn(2, 3, 4)
        for fn in (sequential_scan, parallel_scan, associative_scan, chunked_scan):
            y, h = fn(a, b, h0)
            self.assertEqual(y.shape, (2, 0, 3, 4), fn.__name__)
            self.assert_max_diff(h, h0, 0.0, f"{fn.__name__} h")

    def test_single_token(self):
        a = torch.tensor([[[[0.5]]]])  # (1, 1, 1, 1)
        b = torch.tensor([[[[2.0]]]])
        h0 = torch.tensor([[[3.0]]])
        expected = a * h0 + b
        for fn in (sequential_scan, parallel_scan, associative_scan, chunked_scan):
            y, h = fn(a, b, h0)
            self.assert_max_diff(y[:, 0], expected, 0.0, fn.__name__)
            self.assert_max_diff(h, expected[:, 0], 0.0, f"{fn.__name__} h")
        # reset ilk token'da h0'i yok sayar.
        for fn in (sequential_scan, parallel_scan, chunked_scan):
            y, _ = fn(a, b, h0, reset_indexes=[0])
            self.assert_max_diff(y[:, 0], b, 0.0, f"{fn.__name__} reset")

    def test_bf16_input(self):
        a, b, h0 = make_inputs(B=2, T=40, H=2, D=4, dtype=torch.bfloat16)
        y_ref, h_ref = sequential_scan(a, b, h0)
        for fn in (parallel_scan, chunked_scan):
            y, h = fn(a, b, h0)
            self.assertEqual(y.dtype, torch.float32, "bf16 hesap fp32 dondurmeli")
            self.assertTrue(torch.isfinite(y).all())
            self.assert_max_diff(y, y_ref, 2e-2, f"{fn.__name__} bf16 y")
            self.assert_max_diff(h, h_ref, 2e-2, f"{fn.__name__} bf16 h")

    def test_gradients_match_sequential(self):
        a, b, h0 = make_inputs(B=1, T=12, H=2, D=3, dtype=torch.float64)
        grads = {}
        for fn in (sequential_scan, parallel_scan, chunked_scan):
            aa, bb, hh = a.clone().requires_grad_(), b.clone().requires_grad_(), h0.clone().requires_grad_()
            y, h = fn(aa, bb, hh, chunk_size=5) if fn is chunked_scan else fn(aa, bb, hh)
            (y.square().sum() + h.square().sum()).backward()
            grads[fn.__name__] = (aa.grad.clone(), bb.grad.clone(), hh.grad.clone())
        for name in ("parallel_scan", "chunked_scan"):
            for got, want, label in zip(
                grads[name], grads["sequential_scan"], ("da", "db", "dh0")
            ):
                self.assert_max_diff(got, want, 1e-9, f"{name} {label}")

    def test_invalid_arguments(self):
        a, b, _ = make_inputs(T=8)
        with self.assertRaises(ValueError):
            chunked_scan(a, b, chunk_size=0)
        with self.assertRaises(ValueError):
            sequential_scan(a, b[:, 0])  # b 4 boyutlu degil
        with self.assertRaises(ValueError):
            parallel_scan(a, b, reset_indexes=torch.zeros(3, 8, dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
