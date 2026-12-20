"""WKV-7 CPU referansi ve ABI dogrulama testleri (GPU gerektirmez).

Kernel testleri varsayilan olarak atlanir: GPU'da calistirmak icin
BOZKURT_RUN_GPU_TESTS=1 verilmelidir (GPU baska bir is tarafindan
kullaniliyorken calistirmayin).
"""

import os
import sys
import unittest
from pathlib import Path

import torch

from bozkurt.model.wkv7 import (
    W_SCALE,
    RWKV7TimeMixRef,
    wkv7_backward_ref,
    wkv7_core,
    wkv7_decay,
    wkv7_forward_ref,
)

BUILD_DIR = Path(__file__).resolve().parents[1] / "native" / "cuda" / "engine" / "build"


def load_ext():
    """Derlenmis PyTorch eklentisini yukle (yoksa None)."""
    if str(BUILD_DIR) not in sys.path:
        sys.path.insert(0, str(BUILD_DIR))
    try:
        import bozkurt_cuda_ext  # noqa: F401

        return bozkurt_cuda_ext
    except Exception:
        return None


EXT = load_ext()


def make_inputs(B=2, T=16, H=2, N=8, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    shape = (B, T, H, N)
    return tuple(torch.randn(shape, generator=g, dtype=dtype) for _ in range(6))


def max_abs(x, y):
    return (x - y).abs().max().item()


class Wkv7ReferenceTests(unittest.TestCase):
    def test_decay_range_and_formula(self):
        w_raw = torch.linspace(-30.0, 30.0, 257, dtype=torch.float64)
        w = wkv7_decay(w_raw)
        self.assertTrue(torch.all(w <= 1.0))
        self.assertGreaterEqual(w.min().item(), float(torch.exp(torch.tensor(W_SCALE))) - 1e-6)
        expected = torch.exp(W_SCALE * torch.sigmoid(w_raw))
        self.assertLess(max_abs(w, expected), 1e-12)

    def test_core_matches_matrix_form(self):
        """Ozyineleme, demo'daki matris formuyla ayni olmali."""
        B, T, H, N = 2, 5, 2, 8
        r, w_raw, k, v, a, b = make_inputs(B, T, H, N)
        w = wkv7_decay(w_raw)
        state = torch.randn(B, H, N, N, dtype=torch.float64)
        out, s_out = wkv7_core(r, w, k, v, a, b, state=state)

        S = state.clone()
        ref = torch.empty_like(out)
        for t in range(T):
            aa = a[:, t].unsqueeze(-1)  # [B,H,N,1]
            bb = b[:, t].unsqueeze(-2)  # [B,H,1,N]
            kk = k[:, t].unsqueeze(-2)
            vv = v[:, t].unsqueeze(-1)
            rr = r[:, t].unsqueeze(-1)
            S = S * w[:, t].unsqueeze(-2) + S @ aa @ bb + vv @ kk
            ref[:, t] = (S @ rr).squeeze(-1)
        self.assertLess(max_abs(out, ref), 1e-10)
        self.assertLess(max_abs(s_out, S), 1e-10)

    def test_checkpoints_match_sequential_boundaries(self):
        B, T, H, N, chunk = 2, 12, 2, 8, 4
        r, w_raw, k, v, a, b = make_inputs(B, T, H, N)
        fwd = wkv7_forward_ref(r, w_raw, k, v, a, b, chunk_len=chunk)

        S = torch.zeros(B, H, N, N, dtype=torch.float64)
        for c in range(T // chunk):
            sl = slice(c * chunk, (c + 1) * chunk)
            _, S = wkv7_core(
                r[:, sl], wkv7_decay(w_raw[:, sl]), k[:, sl], v[:, sl], a[:, sl], b[:, sl], state=S
            )
            self.assertLess(max_abs(fwd.s_ckpt[:, :, c], S), 1e-10)
        self.assertLess(max_abs(fwd.s_out, S), 1e-10)

    def test_forward_matches_autograd_shapes_and_dtypes(self):
        B, T, H, N = 2, 8, 2, 4
        r, w_raw, k, v, a, b = make_inputs(B, T, H, N)
        fwd = wkv7_forward_ref(r, w_raw, k, v, a, b, chunk_len=4)
        self.assertEqual(fwd.y.shape, (B, T, H, N))
        self.assertEqual(fwd.sa.shape, (B, T, H, N))
        self.assertEqual(fwd.s_ckpt.shape, (B, H, T // 4, N, N))
        self.assertEqual(fwd.s_out.shape, (B, H, N, N))

    def test_backward_matches_autograd(self):
        """Checkpoint'li ters tarama, otomatik turevle ayni gradyanlari vermeli."""
        B, T, H, N, chunk = 2, 8, 2, 8, 4
        r, w_raw, k, v, a, b = make_inputs(B, T, H, N, seed=1)
        state0 = torch.randn(B, H, N, N, dtype=torch.float64)
        dy = torch.randn(B, T, H, N, dtype=torch.float64)
        ds_out = torch.randn(B, H, N, N, dtype=torch.float64)

        fwd = wkv7_forward_ref(r, w_raw, k, v, a, b, state=state0, chunk_len=chunk)
        man = wkv7_backward_ref(
            dy, r, w_raw, k, v, a, b, fwd.sa, fwd.s_ckpt, ds_out=ds_out, chunk_len=chunk
        )

        leaves = [x.clone().requires_grad_() for x in (r, w_raw, k, v, a, b, state0)]
        rr, ww, kk, vv, aa, bb, s0 = leaves
        out = wkv7_forward_ref(rr, ww, kk, vv, aa, bb, state=s0, chunk_len=chunk)
        ((out.y * dy).sum() + (out.s_out * ds_out).sum()).backward()

        pairs = {
            "dr": (man.dr, rr.grad),
            "dw": (man.dw, ww.grad),
            "dk": (man.dk, kk.grad),
            "dv": (man.dv, vv.grad),
            "da": (man.da, aa.grad),
            "db": (man.db, bb.grad),
            "ds_in": (man.ds_in, s0.grad),
        }
        for name, (got, want) in pairs.items():
            self.assertIsNotNone(want, name)
            self.assertLess(max_abs(got, want), 1e-9, f"{name} mismatch")

    def test_chunk_len_invariance(self):
        """Ayni girdi icin her chunk uzunlugu ayni y ve gradyanlari vermeli."""
        B, T, H, N = 2, 16, 2, 8
        r, w_raw, k, v, a, b = make_inputs(B, T, H, N, seed=2)
        dy = torch.randn(B, T, H, N, dtype=torch.float64)

        ys = []
        for chunk in (4, 8, 16):
            fwd = wkv7_forward_ref(r, w_raw, k, v, a, b, chunk_len=chunk)
            man = wkv7_backward_ref(
                dy, r, w_raw, k, v, a, b, fwd.sa, fwd.s_ckpt, chunk_len=chunk
            )
            leaves = [x.clone().requires_grad_() for x in (r, w_raw, k, v, a, b)]
            out = wkv7_forward_ref(*leaves, chunk_len=chunk)
            (out.y * dy).sum().backward()
            ys.append(fwd.y)
            for name, got, want in zip(
                ("dr", "dw", "dk", "dv", "da", "db"),
                (man.dr, man.dw, man.dk, man.dv, man.da, man.db),
                [leaf.grad for leaf in leaves],
            ):
                scale = max(want.abs().max().item(), 1.0)
                # Ters ozyinelemenin kosulu chunk'la buyur; fp64'te uzun
                # chunk'ta ~1e-8 goreli hata normaldir.
                self.assertLess(
                    max_abs(got, want) / scale, 1e-6, f"{name} chunk={chunk}"
                )
        for y in ys[1:]:
            self.assertLess(max_abs(y, ys[0]), 1e-9)

    def test_state_passing_segments(self):
        """Iki segment, tek seferlik calistirmayla ayni y/state/gradyanlari vermeli."""
        B, T, H, N, chunk = 2, 16, 8, 2, 8
        half = T // 2
        r, w_raw, k, v, a, b = make_inputs(B, T, H, N, seed=3)
        dy = torch.randn(B, T, H, N, dtype=torch.float64)
        ds_out = torch.randn(B, H, N, N, dtype=torch.float64)

        full_fwd = wkv7_forward_ref(r, w_raw, k, v, a, b, chunk_len=chunk)
        full_bwd = wkv7_backward_ref(
            dy, r, w_raw, k, v, a, b, full_fwd.sa, full_fwd.s_ckpt,
            ds_out=ds_out, chunk_len=chunk,
        )

        s = slice(0, half)
        e = slice(half, T)
        fwd1 = wkv7_forward_ref(r[:, s], w_raw[:, s], k[:, s], v[:, s], a[:, s], b[:, s],
                               chunk_len=chunk)
        fwd2 = wkv7_forward_ref(r[:, e], w_raw[:, e], k[:, e], v[:, e], a[:, e], b[:, e],
                               state=fwd1.s_out, chunk_len=chunk)
        self.assertLess(max_abs(torch.cat([fwd1.y, fwd2.y], dim=1), full_fwd.y), 1e-9)
        self.assertLess(max_abs(fwd2.s_out, full_fwd.s_out), 1e-9)

        bwd2 = wkv7_backward_ref(
            dy[:, e], r[:, e], w_raw[:, e], k[:, e], v[:, e], a[:, e], b[:, e],
            fwd2.sa, fwd2.s_ckpt, ds_out=ds_out, chunk_len=chunk,
        )
        bwd1 = wkv7_backward_ref(
            dy[:, s], r[:, s], w_raw[:, s], k[:, s], v[:, s], a[:, s], b[:, s],
            fwd1.sa, fwd1.s_ckpt, ds_out=bwd2.ds_in, chunk_len=chunk,
        )
        for name in ("dr", "dw", "dk", "dv", "da", "db"):
            joined = torch.cat([getattr(bwd1, name), getattr(bwd2, name)], dim=1)
            self.assertLess(max_abs(joined, getattr(full_bwd, name)), 1e-9, name)
        self.assertLess(max_abs(bwd1.ds_in, full_bwd.ds_in), 1e-9)

    def test_time_mix_reference_module(self):
        torch.manual_seed(0)
        mix = RWKV7TimeMixRef(n_embd=16, head_size=4, low_rank=8).double()
        x = torch.randn(2, 6, 16, dtype=torch.float64, requires_grad=True)
        out = mix(x)
        self.assertEqual(out.shape, x.shape)
        out.square().sum().backward()
        self.assertTrue(torch.isfinite(out).all())
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())


@unittest.skipIf(EXT is None, "bozkurt_cuda_ext derlenmemis (native/cuda/engine/build)")
class Wkv7AbiTests(unittest.TestCase):
    """C ABI yardimcilari: yalnizca host tarafi, GPU'ya dokunmaz."""

    def test_state_bytes(self):
        self.assertEqual(EXT.wkv7_state_bytes(2, 3, 64), 2 * 3 * 64 * 64 * 4)
        self.assertEqual(EXT.wkv7_state_bytes(1, 1, 128), 128 * 128 * 4)
        self.assertEqual(EXT.wkv7_state_bytes(0, 3, 64), 0)
        self.assertEqual(EXT.wkv7_state_bytes(2, 3, 32), 0)
        self.assertEqual(EXT.wkv7_state_bytes(1 << 40, 1 << 20, 64), 0)  # overflow -> 0

    def test_checkpoint_bytes(self):
        self.assertEqual(
            EXT.wkv7_checkpoint_bytes(2, 32, 3, 64, 16), 2 * 3 * 2 * 64 * 64 * 4
        )
        self.assertEqual(EXT.wkv7_checkpoint_bytes(2, 32, 3, 64, 8), 2 * 3 * 4 * 64 * 64 * 4)
        self.assertEqual(EXT.wkv7_checkpoint_bytes(2, 33, 3, 64, 16), 0)  # T % chunk != 0
        self.assertEqual(EXT.wkv7_checkpoint_bytes(2, 32, 3, 64, 0), 0)

    def test_workspace_bytes(self):
        self.assertEqual(EXT.wkv7_workspace_bytes(2, 32, 3, 64, 16), 0)

    def test_check_dims(self):
        ok = EXT.wkv7_check_dims
        self.assertEqual(ok(2, 32, 3, 64, 16, torch.float32), 0)
        self.assertEqual(ok(2, 32, 3, 64, 16, torch.bfloat16), 0)
        self.assertEqual(ok(2, 32, 3, 64, 16, torch.float16), 0)
        self.assertEqual(ok(2, 32, 3, 128, 16, torch.float32), 0)
        for bad in (
            (0, 32, 3, 64, 16),
            (2, 0, 3, 64, 16),
            (2, 32, 0, 64, 16),
            (2, 32, 3, 32, 16),
            (2, 32, 3, 64, 0),
            (1 << 40, 1 << 20, 1, 64, 16),  # element count overflow
            (70000, 1, 1, 64, 16),         # batch > gridDim.y limit
        ):
            self.assertEqual(ok(*bad, torch.float32), 1, str(bad))


@unittest.skipUnless(
    os.environ.get("BOZKURT_RUN_GPU_TESTS") == "1"
    and torch.cuda.is_available()
    and EXT is not None,
    "GPU testi: BOZKURT_RUN_GPU_TESTS=1 + CUDA + derlenmis eklenti gerekir",
)
class Wkv7GpuTests(unittest.TestCase):
    """Kernel'i GPU'da referansla karsilastirir (varsayilan kapali)."""

    def _inputs(self, dtype, B=2, T=16, H=2, N=64):
        g = torch.Generator().manual_seed(0)
        shape = (B, T, H, N)
        cpu = [torch.randn(shape, generator=g, dtype=torch.float32) for _ in range(6)]
        return [x.to("cuda", dtype=dtype) for x in cpu], cpu

    def test_forward_and_backward_match_reference(self):
        for dtype, tol in ((torch.float32, 2e-4), (torch.bfloat16, 2e-2)):
            dev, cpu = self._inputs(dtype)
            r, w, k, v, a, b = dev
            r0, w0, k0, v0, a0, b0 = cpu
            dy = torch.randn_like(r)
            chunk = 8

            y, sa, s_ckpt = EXT.wkv7_forward(r, w, k, v, a, b, chunk)
            ref = wkv7_forward_ref(r0, w0, k0, v0, a0, b0, chunk_len=chunk)
            self.assertLess(
                (y.float().cpu() - ref.y).abs().max().item(), tol, str(dtype)
            )
            self.assertLess((sa.cpu() - ref.sa).abs().max().item(), tol, str(dtype))

            grads = EXT.wkv7_backward(dy, r, w, k, v, a, b, sa, s_ckpt, chunk)
            ref_bwd = wkv7_backward_ref(
                dy.float().cpu(), r0, w0, k0, v0, a0, b0, ref.sa, ref.s_ckpt,
                chunk_len=chunk,
            )
            for got, name in zip(grads, ("dr", "dw", "dk", "dv", "da", "db")):
                self.assertLess(
                    (got.float().cpu() - getattr(ref_bwd, name)).abs().max().item(),
                    tol,
                    f"{dtype} {name}",
                )


if __name__ == "__main__":
    unittest.main()
