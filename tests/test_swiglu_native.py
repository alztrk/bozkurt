"""Fused SwiGLU koprusu (native/cuda/engine/swiglu_ops.py) ve FFN entegrasyonu.

GPU karsilastirmasi varsayilan olarak atlanir: calistirmak icin
BOZKURT_RUN_GPU_TESTS=1 verilmelidir (GPU baska bir is tarafindan
kullaniliyorken calistirmayin). CPU'da torch yolu, fallback ve autograd
gradyanlari dogrulanir.
"""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model import ffn as ffn_mod

OPS_PATH = (
    Path(__file__).resolve().parents[1] / "native" / "cuda" / "engine" / "swiglu_ops.py"
)


def load_ops():
    """Kopru modulunu ffn'den bagimsiz bir kopya olarak yukle."""
    spec = importlib.util.spec_from_file_location("bozkurt_swiglu_ops_test", OPS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OPS = load_ops()


def small_config(**overrides) -> ModelConfig:
    kwargs = dict(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=300, max_seq_len=64,
    )
    kwargs.update(overrides)
    return ModelConfig(**kwargs)


def reset_ffn_native() -> None:
    """ffn modulunun native yukleme onbellegini sifirla."""
    ffn_mod._NATIVE_MODULE = None
    ffn_mod._NATIVE_TRIED = False
    ffn_mod._NATIVE_ERROR = None
    ffn_mod._NATIVE_WARNED = False


def gpu_ready() -> bool:
    return (
        os.environ.get("BOZKURT_RUN_GPU_TESTS") == "1"
        and torch.cuda.is_available()
        and OPS.available()
    )


class SwiGLUBridgeTests(unittest.TestCase):
    """swiglu_ops.py: uzanti yokken guvenli davranis ve ortam secimi."""

    def setUp(self) -> None:
        OPS._reset()

    def tearDown(self) -> None:
        OPS._reset()

    def test_available_false_without_extension(self) -> None:
        with mock.patch.object(OPS, "_MODULE_NAME", "_bozkurt_cuda_ext_missing_"):
            self.assertFalse(OPS.available())
            self.assertIsNotNone(OPS.load_error())

    def test_swiglu_none_without_extension(self) -> None:
        with mock.patch.object(OPS, "_load_ext", return_value=None):
            self.assertFalse(OPS.available())
            self.assertIsNone(OPS.swiglu(torch.randn(2, 4), torch.randn(2, 4)))

    def test_swiglu_none_on_cpu_even_when_loaded(self) -> None:
        class _Ext:
            def swiglu_forward(self, gate, up):  # pragma: no cover - cagrilmamali
                raise AssertionError("CPU'da cekirdek cagrilmamali")

            def swiglu_backward(self, dout, gate, up):  # pragma: no cover
                raise AssertionError("CPU'da cekirdek cagrilmamali")

        with mock.patch.object(OPS, "_load_ext", return_value=_Ext()):
            self.assertIsNone(OPS.swiglu(torch.randn(2, 4), torch.randn(2, 4)))

    def test_backend_env(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BOZKURT_FUSED_SWIGLU", None)
            self.assertEqual(OPS.backend(), "auto")
        for value in ("torch", "native", "auto", " NATIVE "):
            with mock.patch.dict(os.environ, {"BOZKURT_FUSED_SWIGLU": value}):
                self.assertEqual(OPS.backend(), value.strip().lower())

    def test_available_true_when_build_exists(self) -> None:
        build = OPS._DEFAULT_BUILD_DIR
        has_ext = build.is_dir() and any(build.glob("bozkurt_cuda_ext*"))
        if not has_ext:
            self.skipTest(f"derlenmis uzanti yok: {build}")
        self.assertTrue(OPS.available(), OPS.load_error())


class SwiGLUFFNTests(unittest.TestCase):
    """ffn.py: varsayilan yol degismemis, env secenegi ve CPU gradyanlari."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        reset_ffn_native()

    def tearDown(self) -> None:
        reset_ffn_native()

    def _no_native(self):
        return mock.patch.object(
            ffn_mod,
            "_native_ops",
            side_effect=AssertionError("bu yolda native denenmemeli"),
        )

    def test_auto_on_cpu_is_exact_torch_fallback(self) -> None:
        gate, up = torch.randn(4, 8), torch.randn(4, 8)
        with mock.patch.dict(os.environ, {"BOZKURT_FUSED_SWIGLU": "auto"}):
            with self._no_native():
                out = ffn_mod.swiglu_activation(gate, up)
        self.assertTrue(torch.equal(out, F.silu(gate) * up))

    def test_torch_backend_never_touches_native(self) -> None:
        gate, up = torch.randn(4, 8), torch.randn(4, 8)
        with mock.patch.dict(os.environ, {"BOZKURT_FUSED_SWIGLU": "torch"}):
            with self._no_native():
                out = ffn_mod.swiglu_activation(gate, up)
        self.assertTrue(torch.equal(out, F.silu(gate) * up))

    def test_native_env_on_cpu_falls_back(self) -> None:
        gate = torch.randn(4, 8, requires_grad=True)
        up = torch.randn(4, 8)
        with mock.patch.dict(os.environ, {"BOZKURT_FUSED_SWIGLU": "native"}):
            out = ffn_mod.swiglu_activation(gate, up)
        self.assertTrue(torch.equal(out, F.silu(gate) * up))
        out.sum().backward()
        self.assertIsNotNone(gate.grad)
        self.assertTrue(torch.isfinite(gate.grad).all())

    def test_ffn_cpu_matches_manual_composition(self) -> None:
        ffn = ffn_mod.SwiGLU(small_config())
        x = torch.randn(2, 4, 32)
        h = ffn.sub_norm(x) if ffn.sub_norm is not None else x
        gate, up = ffn.gate_up_proj(h).chunk(2, dim=-1)
        expected = ffn.down_proj(F.silu(gate) * up)
        for backend in ("auto", "torch"):
            with self.subTest(backend=backend):
                with mock.patch.dict(os.environ, {"BOZKURT_FUSED_SWIGLU": backend}):
                    with self._no_native():
                        out = ffn(x)
                self.assertTrue(torch.equal(out, expected))

    def test_cpu_autograd_gradcheck(self) -> None:
        gate = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
        up = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
        with mock.patch.dict(os.environ, {"BOZKURT_FUSED_SWIGLU": "auto"}):
            self.assertTrue(
                torch.autograd.gradcheck(ffn_mod.swiglu_activation, (gate, up))
            )

    def test_ffn_backward_finite(self) -> None:
        ffn = ffn_mod.SwiGLU(small_config())
        x = torch.randn(2, 4, 32, requires_grad=True)
        ffn(x).square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(ffn.gate_up_proj.weight.grad).all())
        self.assertTrue(torch.isfinite(ffn.down_proj.weight.grad).all())


@unittest.skipUnless(
    gpu_ready(),
    "GPU testi: BOZKURT_RUN_GPU_TESTS=1 + CUDA + derlenmis eklenti gerekir",
)
class SwiGLUGpuTests(unittest.TestCase):
    """Kernel'i torch referansiyla karsilastirir (varsayilan kapali)."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        reset_ffn_native()

    def tearDown(self) -> None:
        reset_ffn_native()

    def test_native_matches_torch_forward_backward(self) -> None:
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 5e-2)):
            with self.subTest(dtype=str(dtype)):
                gate = torch.randn(64, 128, device="cuda", dtype=dtype)
                up = torch.randn(64, 128, device="cuda", dtype=dtype)
                dout = torch.randn(64, 128, device="cuda", dtype=dtype)

                gate_ref = gate.float().clone().requires_grad_()
                up_ref = up.float().clone().requires_grad_()
                ref = F.silu(gate_ref) * up_ref
                ref.backward(dout.float())

                gate_n = gate.clone().requires_grad_()
                up_n = up.clone().requires_grad_()
                out = OPS.swiglu(gate_n, up_n)
                self.assertIsNotNone(out)
                self.assertEqual(out.dtype, dtype)
                out.backward(dout)

                self.assertLess((out.float() - ref).abs().max().item(), tol)
                self.assertLess(
                    (gate_n.grad.float() - gate_ref.grad).abs().max().item(), tol
                )
                self.assertLess(
                    (up_n.grad.float() - up_ref.grad).abs().max().item(), tol
                )

    def test_torch_backend_never_touches_native_on_gpu(self) -> None:
        gate, up = (
            torch.randn(8, 16, device="cuda") for _ in range(2)
        )
        with mock.patch.dict(os.environ, {"BOZKURT_FUSED_SWIGLU": "torch"}):
            with mock.patch.object(
                ffn_mod,
                "_native_ops",
                side_effect=AssertionError("torch seciliyken native denenmemeli"),
            ):
                out = ffn_mod.swiglu_activation(gate, up)
        self.assertTrue(torch.equal(out, F.silu(gate) * up))

    def test_ffn_native_matches_torch_on_gpu(self) -> None:
        cfg = small_config()
        ffn = ffn_mod.SwiGLU(cfg).cuda()
        ffn_ref = ffn_mod.SwiGLU(cfg).cuda()
        ffn_ref.load_state_dict(ffn.state_dict())

        x = torch.randn(2, 4, 32, device="cuda")
        with mock.patch.dict(os.environ, {"BOZKURT_FUSED_SWIGLU": "native"}):
            x_native = x.clone().requires_grad_()
            out_native = ffn(x_native)
            out_native.square().sum().backward()
        with mock.patch.dict(os.environ, {"BOZKURT_FUSED_SWIGLU": "torch"}):
            x_torch = x.clone().requires_grad_()
            out_torch = ffn_ref(x_torch)
            out_torch.square().sum().backward()

        torch.testing.assert_close(out_native, out_torch, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(x_native.grad, x_torch.grad, atol=1e-5, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
