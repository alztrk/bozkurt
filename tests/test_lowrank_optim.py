"""Dusuk dereceli optimizer'lar: GaLore, ReLoRA, APOLLO, LISA.

Her optimizer icin: kuadratikte kayip azalmasi, state_dict roundtrip, alt uzay
yenileme adiminda gradyan akisi ve bellek muhasebesi tutarliligi.
"""

import copy
import unittest

import torch

from bozkurt.lowrank_optim import (
    APOLLOAdamW,
    GaLoreAdamW,
    LISAAdamW,
    ReLoRAAdamW,
)

# Kisa kosularda hizli yakinsasin diye rank kucuk, yenileme sikligi orta.
CASES = {
    "galore": (GaLoreAdamW, dict(lr=0.03, rank=4, update_proj_gap=10)),
    "relora": (ReLoRAAdamW, dict(lr=0.05, rank=4, merge_every=25)),
    "apollo": (APOLLOAdamW, dict(lr=0.03, rank=4)),
    "lisa": (LISAAdamW, dict(lr=0.03, rank=4, update_proj_gap=10, keep_frac=0.5)),
}

# Roundtrip testinde gelecekteki rastgele yenilemeyi kapatmak icin buyuk aralik.
REPLAY_KWARGS = {
    "galore": dict(lr=0.01, rank=3, update_proj_gap=1000),
    "relora": dict(lr=0.02, rank=3, merge_every=1000),
    "apollo": dict(lr=0.01, rank=3),
    "lisa": dict(lr=0.01, rank=3, update_proj_gap=1000, keep_frac=0.5),
}


class TestLowRankOptimizers(unittest.TestCase):
    def test_quadratic_decreases(self) -> None:
        for name, (cls, kwargs) in CASES.items():
            with self.subTest(optimizer=name):
                torch.manual_seed(0)
                w = torch.nn.Parameter(torch.randn(8, 8))
                target = torch.randn(8, 8)
                vec = torch.nn.Parameter(torch.randn(8))
                opt = cls([w, vec], **kwargs)
                losses = []
                for _ in range(200):
                    opt.zero_grad()
                    loss = ((w - target) ** 2).mean() + (vec**2).mean()
                    loss.backward()
                    opt.step()
                    losses.append(float(loss.detach()))
                self.assertLess(losses[-1], losses[0] * 0.6,
                                f"{name}: {losses[0]:.4f} -> {losses[-1]:.4f}")
                self.assertTrue(torch.isfinite(w).all())

    def test_shapes_and_1d_fallback(self) -> None:
        for name, (cls, kwargs) in CASES.items():
            with self.subTest(optimizer=name):
                torch.manual_seed(0)
                for shape in ((8, 5), (5, 8), (4, 4)):
                    w = torch.nn.Parameter(torch.randn(*shape))
                    vec = torch.nn.Parameter(torch.randn(7))
                    opt = cls([w, vec], **kwargs)
                    for _ in range(3):
                        w.grad = torch.randn_like(w)
                        vec.grad = torch.randn_like(vec)
                        opt.step()
                    self.assertTrue(torch.isfinite(w).all())
                    self.assertTrue(torch.isfinite(vec).all())

    def test_state_dict_roundtrip(self) -> None:
        for name, cls in (("galore", GaLoreAdamW), ("relora", ReLoRAAdamW),
                          ("apollo", APOLLOAdamW), ("lisa", LISAAdamW)):
            with self.subTest(optimizer=name):
                kwargs = REPLAY_KWARGS[name]
                torch.manual_seed(0)
                w = torch.nn.Parameter(torch.randn(6, 5))
                opt = cls([w], **kwargs)
                for _ in range(3):
                    w.grad = torch.randn_like(w)
                    opt.step()
                state = copy.deepcopy(opt.state_dict())
                bytes_before = opt.state_bytes()

                w2 = torch.nn.Parameter(w.detach().clone())
                opt2 = cls([w2], **kwargs)
                opt2.load_state_dict(state)
                self.assertEqual(opt2.state_bytes(), bytes_before)

                for _ in range(4):
                    grad = torch.randn_like(w)
                    w.grad = grad
                    w2.grad = grad.clone()
                    opt.step()
                    opt2.step()
                    self.assertTrue(torch.equal(w, w2))

    def test_memory_accounting_consistent(self) -> None:
        for name, (cls, kwargs) in CASES.items():
            with self.subTest(optimizer=name):
                torch.manual_seed(0)
                w = torch.nn.Parameter(torch.randn(32, 16))
                vec = torch.nn.Parameter(torch.randn(16))
                opt = cls([w, vec], **kwargs)
                adamw_bytes = 2 * (w.numel() + vec.numel()) * 4
                gap = kwargs.get("update_proj_gap", 0)
                for step in range(1, max(2 * gap, 3) + 1):
                    w.grad = torch.randn_like(w)
                    vec.grad = torch.randn_like(vec)
                    opt.step()
                    # Yenileme adimlarinda da (m/v sifirlanip yeniden kurulsa da)
                    # olculen ve teorik toplam ayni kalmali.
                    self.assertEqual(opt.state_bytes(),
                                     opt.theoretical_state_bytes(),
                                     f"{name} adim {step}")
                    self.assertLess(opt.state_bytes(), adamw_bytes, name)

    def test_projection_orthonormal(self) -> None:
        for name, (cls, kwargs) in CASES.items():
            if name == "relora":
                continue
            with self.subTest(optimizer=name):
                torch.manual_seed(0)
                w = torch.nn.Parameter(torch.randn(12, 7))
                opt = cls([w], **kwargs)
                w.grad = torch.randn_like(w)
                opt.step()
                proj = opt.state[w]["proj"]
                gram = proj.t() @ proj
                self.assertTrue(torch.allclose(
                    gram, torch.eye(proj.shape[1]), atol=1e-5))

    def test_refresh_step_keeps_gradient_flow(self) -> None:
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(16, 8))
        opt = GaLoreAdamW([w], lr=0.01, rank=3, update_proj_gap=4)
        previous = w.detach().clone()
        for _ in range(12):
            opt.zero_grad()
            ((w - 1.0) ** 2).mean().backward()
            opt.step()
            self.assertTrue(torch.isfinite(w).all())
            self.assertFalse(torch.equal(w, previous))
            previous = w.detach().clone()
        # Error feedback tamponu dolmus olmali (gradyan alt uzayda tam degil).
        self.assertGreater(float(opt.state[w]["err"].abs().sum()), 0.0)

    def test_lisa_refresh_reselects(self) -> None:
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(16, 8))
        opt = LISAAdamW([w], lr=0.01, rank=4, update_proj_gap=3, keep_frac=0.5)
        previous_proj = None
        for step in range(1, 8):
            w.grad = torch.randn_like(w)
            opt.step()
            proj = opt.state[w]["proj"]
            self.assertEqual(opt.state[w]["idx"].numel(), 16)  # 0.5 * 4 * 8
            if previous_proj is not None and (step - 1) % 3 == 0:
                self.assertFalse(torch.equal(proj, previous_proj))
            previous_proj = proj.clone()

    def test_relora_merge_resets_factors(self) -> None:
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(16, 8))
        opt = ReLoRAAdamW([w], lr=0.05, rank=4, merge_every=5)
        for _ in range(5):
            w.grad = torch.randn_like(w)
            opt.step()
        state = opt.state[w]
        self.assertEqual(state["since_merge"], 0)
        self.assertTrue(torch.all(state["B"] == 0))
        self.assertTrue(torch.isfinite(w).all())

    def test_use_lowrank_false_group_is_full_adam(self) -> None:
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(16, 8))
        opt = GaLoreAdamW([{"params": [w], "use_lowrank": False}], rank=4)
        w.grad = torch.randn_like(w)
        opt.step()
        self.assertEqual(opt.state_bytes(), 2 * w.numel() * 4)
        self.assertEqual(opt.theoretical_state_bytes(), 2 * w.numel() * 4)

    def test_rank_clamped_to_shape(self) -> None:
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(6, 3))
        opt = GaLoreAdamW([w], rank=32)
        w.grad = torch.randn_like(w)
        opt.step()
        self.assertEqual(opt.state[w]["proj"].shape[1], 3)


if __name__ == "__main__":
    unittest.main()
