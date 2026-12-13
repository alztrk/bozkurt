"""HybridMuonAdamW (NorMuon) testleri."""

import unittest

import torch

from bozkurt.optimizer import HybridMuonAdamW, _ns5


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


if __name__ == "__main__":
    unittest.main()
