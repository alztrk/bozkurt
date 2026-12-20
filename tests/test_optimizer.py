"""HybridMuonAdamW (NorMuon) ve ogrenme verimliligi optimizer adaylari."""

import unittest

import torch

from bozkurt.optimizer import (
    AdEMAMix,
    Adafactor,
    CautiousAdamW,
    HybridMuonAdamW,
    Lion,
    ScheduleFreeAdamW,
    _ns5,
    adaptive_gradient_clipping_,
    centralize_gradients_,
)


class TestNS5(unittest.TestCase):
    def test_singular_values_near_one(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(32, 16)
        y = _ns5(x)
        sv = torch.linalg.svdvals(y.float())
        self.assertLess(float(sv.std() / sv.mean()), 0.25)

    def test_wide_matrix(self) -> None:
        torch.manual_seed(0)
        y = _ns5(torch.randn(16, 32))
        self.assertEqual(y.shape, (16, 32))


class TestHybridMuonAdamW(unittest.TestCase):
    def test_quadratic_decreases(self) -> None:
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(8, 8))
        target = torch.randn(8, 8)
        vec = torch.nn.Parameter(torch.randn(8))
        opt = HybridMuonAdamW(
            [
                {"params": [w], "use_muon": True, "lr": 0.05},
                {"params": [vec], "use_muon": False, "lr": 0.01},
            ],
            lr=0.01, weight_decay=0.0,
        )
        losses = []
        for _ in range(250):
            opt.zero_grad()
            loss = ((w - target) ** 2).mean() + (vec**2).mean()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        self.assertLess(losses[-1], losses[0] * 0.5)
        self.assertTrue(all(torch.isfinite(torch.tensor(losses))))

    def test_state_dict_roundtrip(self) -> None:
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(4, 4))
        opt = HybridMuonAdamW([{"params": [w], "use_muon": True, "lr": 0.02}])
        loss = (w**2).mean()
        loss.backward()
        opt.step()
        state = opt.state_dict()
        w2 = torch.nn.Parameter(w.detach().clone())
        opt2 = HybridMuonAdamW([{"params": [w2], "use_muon": True, "lr": 0.02}])
        opt2.load_state_dict(state)
        self.assertEqual(len(opt2.state[w2]), len(opt.state[w]))


class TestCandidateOptimizers(unittest.TestCase):
    """Her aday ayni kuadratikte kaybi belirgin indirmeli ve state tasimali."""

    CASES = {
        "lion": (Lion, dict(lr=0.02)),
        "cautious": (CautiousAdamW, dict(lr=0.03)),
        "adafactor": (Adafactor, dict(lr=0.03, relative_step=False)),
        "ademamix": (AdEMAMix, dict(lr=0.03)),
        "schedulefree": (ScheduleFreeAdamW, dict(lr=0.03)),
    }

    def test_quadratic_decreases(self) -> None:
        for name, (cls, kwargs) in self.CASES.items():
            with self.subTest(optimizer=name):
                torch.manual_seed(0)
                w = torch.nn.Parameter(torch.randn(8, 8))
                target = torch.randn(8, 8)
                opt = cls([w], **kwargs)
                losses = []
                for _ in range(200):
                    opt.zero_grad()
                    loss = ((w - target) ** 2).mean()
                    loss.backward()
                    if isinstance(opt, ScheduleFreeAdamW):
                        opt.train()
                    opt.step()
                    losses.append(float(loss.detach()))
                self.assertLess(losses[-1], losses[0] * 0.6,
                                f"{name}: {losses[0]:.4f} -> {losses[-1]:.4f}")

    def test_state_dict_roundtrip(self) -> None:
        for name, (cls, kwargs) in self.CASES.items():
            with self.subTest(optimizer=name):
                torch.manual_seed(0)
                w = torch.nn.Parameter(torch.randn(4, 4))
                opt = cls([w], **kwargs)
                if isinstance(opt, ScheduleFreeAdamW):
                    opt.train()
                ((w**2).mean()).backward()
                opt.step()
                state = opt.state_dict()
                w2 = torch.nn.Parameter(w.detach().clone())
                opt2 = cls([w2], **kwargs)
                opt2.load_state_dict(state)
                self.assertEqual(len(opt2.state[w2]), len(opt.state[w]))

    def test_muon_row_norm_ablation_runs(self) -> None:
        torch.manual_seed(0)
        w = torch.nn.Parameter(torch.randn(8, 8))
        opt = HybridMuonAdamW([{"params": [w], "use_muon": True, "lr": 0.05}],
                              row_norm=False)
        ((w**2).mean()).backward()
        opt.step()
        self.assertTrue(torch.isfinite(w).all())

    def test_gradient_helpers(self) -> None:
        p = torch.nn.Parameter(torch.randn(4, 4))
        p.grad = torch.randn(4, 4)
        before = p.grad.norm().item()
        centralize_gradients_([p])
        self.assertLess(p.grad.mean().abs().item(), 1e-6)
        adaptive_gradient_clipping_([p], clip=0.01)
        self.assertLessEqual(p.grad.norm().item(), before + 1e-6)


if __name__ == "__main__":
    unittest.main()
