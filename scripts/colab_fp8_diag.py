"""FP8 derlenmis kosuda NaN'in hangi adimda geldigini bulur."""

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

    for use_compile in (False, True):
        torch.manual_seed(41)
        config = get_model_config("50m")
        model = CausalTransformer(config).cuda()
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        convert_to_float8_training(model, config=Float8LinearConfig())
        if use_compile:
            model = torch.compile(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
        ids = torch.randint(0, config.vocab_size, (12, 1025), device="cuda")
        inputs, targets = ids[:, :-1], ids[:, 1:]
        losses = []
        for _ in range(10):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inputs)
                loss = chunked_cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        print(f"compile={use_compile} losses={[round(x, 3) for x in losses]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
