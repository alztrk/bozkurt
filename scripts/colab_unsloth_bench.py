"""Colab'da Unsloth CE vs Liger vs chunked CE karsilastirmasi (ayri surecler).

Unsloth kernelleri tek dosya vendoring ile kurulur (Apache-2.0, bkz.
research/unsloth-kernels.md); tam unsloth paketi kurulmaz.
"""

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")
PKG_ROOT = Path("/content/unsloth_pkg")

FILES = {
    "unsloth/__init__.py": "",
    "unsloth/rocm_build.py": "https://raw.githubusercontent.com/unslothai/unsloth/main/unsloth/rocm_build.py",
    "unsloth/device_type.py": "https://raw.githubusercontent.com/unslothai/unsloth/main/unsloth/device_type.py",
    "unsloth/kernels/__init__.py": "",
    "unsloth/kernels/utils.py": "https://raw.githubusercontent.com/unslothai/unsloth/main/unsloth/kernels/utils.py",
    "unsloth/kernels/rope_embedding.py": "https://raw.githubusercontent.com/unslothai/unsloth/main/unsloth/kernels/rope_embedding.py",
    "unsloth/kernels/cross_entropy_loss.py": "https://raw.githubusercontent.com/unslothai/unsloth/main/unsloth/kernels/cross_entropy_loss.py",
}

RUNNER = """
import json, sys, time
sys.path.insert(0, "/content/bozkurt_test/src")
sys.path.insert(0, "/content/bozkurt_test")
import torch
from bozkurt.config import get_model_config
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import chunked_cross_entropy

mode = sys.argv[1]
torch.manual_seed(41)
config = get_model_config("50m")
model = CausalTransformer(config).cuda()
compiled = torch.compile(model)
trunk = torch.compile(lambda ids: model._run_trunk(ids, None, 0, False, None)[0])
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
ids = torch.randint(0, config.vocab_size, (12, 1025), device="cuda")
inputs, targets = ids[:, :-1], ids[:, 1:]

def step():
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if mode == "liger":
            from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
            hidden = trunk(inputs)
            loss = liger_fused_linear_cross_entropy(
                hidden.reshape(-1, hidden.shape[-1]),
                model.token_embedding.weight,
                targets.reshape(-1),
            )
        elif mode == "unsloth":
            from unsloth.kernels.cross_entropy_loss import fast_cross_entropy_loss
            logits = compiled(inputs)
            loss = fast_cross_entropy_loss(logits, targets)
        else:
            logits = compiled(inputs)
            loss = chunked_cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    return float(loss.item())

model.train()
loss = 0.0
for _ in range(10):
    loss = step()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
start = time.time()
for _ in range(20):
    loss = step()
torch.cuda.synchronize()
print("RESULT_JSON:" + json.dumps({
    "mode": mode, "final_loss": loss,
    "tokens_per_second": 20 * 12 * 1024 / (time.time() - start),
    "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
}))
"""


def prepare_unsloth_pkg() -> None:
    import urllib.request

    for relative, url in FILES.items():
        target = PKG_ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if url:
            urllib.request.urlretrieve(url, target)
        else:
            target.write_text("", encoding="utf-8")


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "src").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "liger-kernel", "unsloth"], check=True)
    import torch

    print("device:", torch.cuda.get_device_name(0), flush=True)
    for mode in ("logits", "unsloth", "liger"):
        proc = subprocess.run(
            [sys.executable, "-c", RUNNER, mode],
            capture_output=True,
            text=True,
        )
        line = next(
            (item for item in proc.stdout.splitlines() if item.startswith("RESULT_JSON:")),
            "",
        )
        if line:
            print(mode, "->", line[len("RESULT_JSON:"):], flush=True)
        else:
            tail = (proc.stderr.strip().splitlines() or ["?"])[-1]
            print(mode, "HATA:", tail[:300], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
