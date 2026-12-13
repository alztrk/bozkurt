"""GPU yolu testleri: CUDA yoksa atlanir (yerel + Colab'da kosulur)."""

import unittest

import torch
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.transformer import CausalTransformer


def small_config() -> ModelConfig:
    return ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=300, max_seq_len=2048,
    )


@unittest.skipUnless(torch.cuda.is_available(), "GPU yok")
class GpuPathTests(unittest.TestCase):
    def test_forward_backward_autocast(self) -> None:
        torch.manual_seed(0)
        model = CausalTransformer(small_config()).cuda()
        model.train()
        ids = torch.randint(0, 300, (2, 16), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(ids)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, 300), ids[:, 1:].reshape(-1)
            )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        grad = model.token_embedding.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())

    def test_cuda_logits_match_cpu(self) -> None:
        torch.manual_seed(0)
        cpu_model = CausalTransformer(small_config()).eval()
        cuda_model = CausalTransformer(small_config()).eval().cuda()
        cuda_model.load_state_dict(cpu_model.state_dict())
        ids = torch.randint(0, 300, (1, 12))
        with torch.no_grad():
            expected = cpu_model(ids)
            actual = cuda_model(ids.cuda()).cpu()
        self.assertTrue(torch.allclose(actual, expected, atol=1e-3))

    def test_generate_on_cuda(self) -> None:
        torch.manual_seed(0)
        model = CausalTransformer(small_config()).eval().cuda()
        prompt = torch.randint(0, 300, (1, 4), device="cuda")
        out = model.generate(prompt, max_new_tokens=5)
        self.assertEqual(out.shape, (1, 9))
        self.assertTrue(((out >= 0) & (out < 300)).all())

    def test_long_context_forward_on_cuda(self) -> None:
        torch.manual_seed(0)
        model = CausalTransformer(small_config()).eval().cuda()
        ids = torch.randint(0, 300, (1, 2048), device="cuda")
        with torch.no_grad():
            logits = model(ids)
        self.assertEqual(logits.shape, (1, 2048, 300))
        self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
