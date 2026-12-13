"""Colab'da tek ayar profili: en pahali CUDA cekirdekleri (zip yuklenmis olmali)."""

import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "src").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

    import torch
    from torch.nn import functional as F

    from bozkurt.config import get_model_config
    from bozkurt.model.transformer import CausalTransformer
    from bozkurt.train import chunked_cross_entropy

    config = get_model_config("50m")
    model = CausalTransformer(config).cuda()
    model = torch.compile(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    ids = torch.randint(0, config.vocab_size, (16, 1025), device="cuda")
    inputs, targets = ids[:, :-1], ids[:, 1:]

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = chunked_cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()

    model.train()
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
        for _ in range(10):
            step()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
