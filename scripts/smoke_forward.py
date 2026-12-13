"""50M modelle tek adimlik egitim smoke testi (rastgele tokenlar)."""

import torch
from torch.nn import functional as F

from bozkurt.config import get_model_config
from bozkurt.model.transformer import CausalTransformer


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = get_model_config("50m")
    model = CausalTransformer(config).to(device)
    print(f"device={device} params={model.parameter_count():,}")

    torch.manual_seed(0)
    ids = torch.randint(0, config.vocab_size, (1, 64), device=device)
    ctx = torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else _null()
    with ctx:
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, config.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()
    grad_ok = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    print(f"logits={tuple(logits.shape)} loss={loss.item():.4f} grads_finite={grad_ok}")


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


if __name__ == "__main__":
    main()
