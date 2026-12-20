"""SCALE semantigi ve birlesik qkv_proj/gate_up_proj parametre grubu testleri.

Parametre gruplama train.py:442-469'daki kurulumu aynalar. Muon tarafinda
birlesik tensorler tek bir parametre/matris oldugu icin ortogonalizasyonun
tam sekil uzerinde ve matris basina uygulandigi dogrulanir.
"""

import unittest

import torch

from bozkurt.config import ModelConfig
from bozkurt.model.transformer import CausalTransformer
from bozkurt.optimizer import (
    HybridMuonAdamW,
    SCALE,
    _ns5,
    _ns_batched,
)


def train_like_groups(model: CausalTransformer):
    """train.py:445-454 gruplamasinin aynasi (kanit: train.py:442-469).

    matrix -> Muon, embed (2B, gomme) -> AdamW+wd, 1B norm/skaler -> AdamW wd'siz.
    """
    embed_id = id(model.token_embedding.weight)
    matrix, wd, nowd = [], [], []
    for name, param in model.named_parameters():
        if param.ndim >= 2 and id(param) != embed_id and not name.endswith("log_alpha"):
            matrix.append(param)
        elif param.ndim >= 2 or name.endswith("log_alpha"):
            wd.append(param)
        else:
            nowd.append(param)
    return matrix, wd, nowd


def make_tiny_model() -> tuple[CausalTransformer, ModelConfig]:
    config = ModelConfig(
        d_model=64, n_layers=2, n_heads=1, ffn_dim=176,
        vocab_size=512, max_seq_len=32,
    )
    torch.manual_seed(0)
    return CausalTransformer(config), config


def _ids(params) -> list[int]:
    return [id(p) for p in params]


class MergedTensorGroupingTests(unittest.TestCase):
    """qkv_proj ve gate_up_proj tek tensor; grup uyeligi train.py ile ayni."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.config = make_tiny_model()
        cls.matrix, cls.wd, cls.nowd = train_like_groups(cls.model)
        cls.named = dict(cls.model.named_parameters())

    def test_merged_qkv_and_gate_up_are_single_muon_params(self) -> None:
        qkv = self.named["blocks.0.attention.qkv_proj.weight"]
        gate_up = self.named["blocks.0.feed_forward.gate_up_proj.weight"]
        matrix_ids = _ids(self.matrix)
        # Tek tensor olarak Muon grubunda: parcalanmis q/k/v veya gate/up yok.
        self.assertIn(id(qkv), matrix_ids)
        self.assertIn(id(gate_up), matrix_ids)
        self.assertEqual(matrix_ids.count(id(qkv)), 1)
        self.assertEqual(matrix_ids.count(id(gate_up)), 1)
        # Birlesik sekiller korunur (MHA: n_kv = n_heads).
        head_dim = self.config.d_model // self.config.n_heads
        n_kv = self.config.layer_n_kv_heads(0)
        self.assertEqual(
            tuple(qkv.shape),
            ((self.config.n_heads + 2 * n_kv) * head_dim, self.config.d_model),
        )
        self.assertEqual(
            tuple(gate_up.shape), (2 * self.config.ffn_dim, self.config.d_model)
        )

    def test_attention_and_ffn_other_matrices_in_muon(self) -> None:
        matrix_ids = _ids(self.matrix)
        for name in (
            "blocks.0.attention.out_proj.weight",
            "blocks.0.feed_forward.down_proj.weight",
            "blocks.1.attention.qkv_proj.weight",
            "blocks.1.feed_forward.gate_up_proj.weight",
        ):
            self.assertIn(id(self.named[name]), matrix_ids, name)

    def test_embedding_and_tied_head_in_adamw_wd_group(self) -> None:
        embed = self.model.token_embedding.weight
        self.assertIn(id(embed), _ids(self.wd))
        self.assertNotIn(id(embed), _ids(self.matrix))
        # Cikti basligi gomme ile tied: ayri bir lm_head parametresi yok.
        tied = [
            name for name, p in self.named.items()
            if p.ndim == 2 and tuple(p.shape) == tuple(embed.shape) and p is not embed
        ]
        self.assertEqual(tied, [])

    def test_norm_params_no_weight_decay(self) -> None:
        nowd_ids = _ids(self.nowd)
        self.assertIn(id(self.model.final_norm.weight), nowd_ids)
        self.assertIn(id(self.named["blocks.0.attention_norm.weight"]), nowd_ids)
        for p in self.nowd:
            self.assertEqual(p.ndim, 1)

    def test_groups_cover_all_params_exactly_once(self) -> None:
        all_ids = _ids(self.model.parameters())
        grouped = _ids(self.matrix) + _ids(self.wd) + _ids(self.nowd)
        self.assertEqual(len(grouped), len(set(grouped)))
        self.assertEqual(set(grouped), set(all_ids))


class MergedTensorOrthogonalizationTests(unittest.TestCase):
    """Muon NS'i her parametre matrisi icin ayri, sekle gore uygulanir."""

    def test_fused_qkv_is_orthogonalized_as_one_matrix(self) -> None:
        torch.manual_seed(0)
        grad = torch.randn(192, 64)
        whole = _ns5(grad)
        self.assertEqual(tuple(whole.shape), (192, 64))
        sv = torch.linalg.svdvals(whole)
        self.assertLess(float(sv.std() / sv.mean()), 0.3)
        # Mantiksal q/k/v parcalari AYRI ortogonalize edilmiyor: birlesik
        # tensorun tam sekli tek matris olarak isleniyor.
        chunked = torch.cat([_ns5(grad[i:i + 64]) for i in (0, 64, 128)], dim=0)
        self.assertFalse(torch.allclose(whole, chunked, atol=1e-3))

    def test_batched_ns_matches_per_matrix(self) -> None:
        torch.manual_seed(0)
        for shape in ((192, 64), (64, 64), (352, 64), (8, 16), (16, 8)):
            with self.subTest(shape=shape):
                x = torch.randn(3, *shape)
                batched = _ns_batched(x, "quintic", 5)
                single = torch.stack([_ns5(x[i], 5) for i in range(3)])
                torch.testing.assert_close(batched, single, rtol=1e-5, atol=1e-6)

    def test_batched_optimizer_matches_sequential(self) -> None:
        torch.manual_seed(0)
        shapes = [(192, 64), (64, 64), (352, 64), (176, 64), (192, 64)]
        base = [torch.randn(*s) for s in shapes]
        grads = [torch.randn(*s) for s in shapes]

        def run(batched: bool) -> list[torch.Tensor]:
            params = [torch.nn.Parameter(p.clone()) for p in base]
            opt = HybridMuonAdamW(
                [{"params": params, "use_muon": True, "lr": 0.02,
                  "batched_ns": batched}],
                lr=3e-4, weight_decay=0.0,
            )
            for _ in range(3):
                for p, g in zip(params, grads):
                    p.grad = g.clone()
                opt.step()
            return [p.detach().clone() for p in params]

        sequential = run(False)
        batched = run(True)
        for got, want in zip(batched, sequential):
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


class NSStepOptionTests(unittest.TestCase):
    """Muon/NorMuon NS butcesi 3 ve 5 adim olarak secilebilir."""

    def test_three_and_five_step_variants(self) -> None:
        torch.manual_seed(0)
        u, _ = torch.linalg.qr(torch.randn(32, 16))
        v, _ = torch.linalg.qr(torch.randn(16, 16))
        x = u @ torch.diag(torch.logspace(-2, 0, 16)) @ v.T

        def spread(steps: int) -> float:
            sv = torch.linalg.svdvals(_ns5(x, steps=steps))
            return float(sv.std() / sv.mean())

        self.assertLess(spread(5), spread(3))
        self.assertLess(spread(3), spread(1))

    def test_constructor_ns_steps_propagates(self) -> None:
        p = torch.nn.Parameter(torch.randn(8, 8))
        opt = HybridMuonAdamW(
            [{"params": [p], "use_muon": True}], lr=0.01, ns_steps=3
        )
        self.assertEqual(opt.defaults["ns_steps"], 3)
        p.grad = torch.randn(8, 8)
        before = p.detach().clone()
        opt.step()
        self.assertTrue(torch.isfinite(p).all())
        self.assertFalse(torch.equal(p.detach(), before))

    def test_muon_step_with_ns3_and_ns5(self) -> None:
        for steps in (3, 5):
            with self.subTest(steps=steps):
                torch.manual_seed(0)
                p = torch.nn.Parameter(torch.randn(16, 8))
                opt = HybridMuonAdamW(
                    [{"params": [p], "use_muon": True, "ns_steps": steps}],
                    lr=0.02,
                )
                p.grad = torch.randn(16, 8)
                opt.step()
                self.assertTrue(torch.isfinite(p).all())


class ScaleSemanticsTests(unittest.TestCase):
    """SCALE: sutun normalizasyonu, son-katman momentumu, 1B AdamW."""

    def test_main_column_normalization(self) -> None:
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(4, 3))
        before = p.detach().clone()
        grad = torch.randn(4, 3)
        p.grad = grad.clone()
        opt = SCALE([{"params": [p], "role": "main"}], lr=0.1)
        opt.step()
        scale = grad.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        expected = before - 0.1 * grad / scale
        torch.testing.assert_close(p.detach(), expected, rtol=1e-6, atol=1e-7)
        # main grubunda momentum state'i yok.
        self.assertEqual(dict(opt.state), {})

    def test_embedding_col_dim_zero(self) -> None:
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(5, 4))
        before = p.detach().clone()
        grad = torch.randn(5, 4)
        p.grad = grad.clone()
        SCALE([{"params": [p], "role": "main", "col_dim": 0}], lr=0.1).step()
        scale = grad.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1e-8)
        expected = before - 0.1 * grad / scale
        torch.testing.assert_close(p.detach(), expected, rtol=1e-6, atol=1e-7)

    def test_secondary_last_layer_momentum(self) -> None:
        torch.manual_seed(1)
        p = torch.nn.Parameter(torch.randn(4, 3))
        opt = SCALE(
            [{"params": [p], "role": "secondary"}], lr=0.1, momentum=0.9
        )
        g1 = torch.randn(4, 3)
        p.grad = g1.clone()
        before1 = p.detach().clone()
        opt.step()
        m1 = 0.1 * g1
        expected1 = before1 - 0.1 * m1 / m1.square().mean(
            dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        torch.testing.assert_close(p.detach(), expected1, rtol=1e-6, atol=1e-7)

        g2 = torch.randn(4, 3)
        p.grad = g2.clone()
        before2 = p.detach().clone()
        opt.step()
        m2 = 0.9 * m1 + 0.1 * g2
        expected2 = before2 - 0.1 * m2 / m2.square().mean(
            dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        torch.testing.assert_close(p.detach(), expected2, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(opt.state[p]["moment1"], m2)

    def test_oned_adamw_official_formula(self) -> None:
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(6))
        before = p.detach().clone()
        grad = torch.randn(6)
        p.grad = grad.clone()
        lr, (b1, b2), eps = 0.05, (0.9, 0.999), 1e-8
        opt = SCALE(
            [{"params": [p], "role": "oned"}], lr=lr, betas=(b1, b2), eps=eps
        )
        opt.step()
        m = (1 - b1) * grad
        v = (1 - b2) * grad.square()
        correction = (1 - b1) / (1 - b2) ** 0.5
        expected = before - lr / correction * m / (eps + v.sqrt())
        torch.testing.assert_close(p.detach(), expected, rtol=1e-6, atol=1e-7)

    def test_weight_decay_is_decoupled(self) -> None:
        p = torch.nn.Parameter(torch.randn(4, 3))
        before = p.detach().clone()
        p.grad = torch.zeros(4, 3)
        SCALE([{"params": [p], "role": "main"}], lr=0.1,
              weight_decay=0.5).step()
        torch.testing.assert_close(
            p.detach(), before * (1 - 0.1 * 0.5), rtol=1e-6, atol=1e-7
        )

    def test_1d_param_in_matrix_group_rejected(self) -> None:
        p = torch.nn.Parameter(torch.randn(4))
        p.grad = torch.randn(4)
        opt = SCALE([{"params": [p], "role": "main"}], lr=0.1)
        with self.assertRaises(ValueError):
            opt.step()

    def test_state_dict_roundtrip(self) -> None:
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(4, 3))
        opt = SCALE(
            [{"params": [p], "role": "secondary"}], lr=0.1, momentum=0.9
        )
        p.grad = torch.randn(4, 3)
        opt.step()
        state = opt.state_dict()
        p2 = torch.nn.Parameter(p.detach().clone())
        opt2 = SCALE(
            [{"params": [p2], "role": "secondary"}], lr=0.1, momentum=0.9
        )
        opt2.load_state_dict(state)
        self.assertIn("moment1", opt2.state[p2])


if __name__ == "__main__":
    unittest.main()
