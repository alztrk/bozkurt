"""Colab'da FP8 (TorchAO) vs BF16 benchmark + kisa kayip paritesi kosar.

Kullanim:
    colab new -s bench-fp8 --gpu L4
    colab upload -s bench-fp8 bozkurt_test.zip /content/bozkurt_test.zip
    colab exec -s bench-fp8 --timeout 1800 -f scripts/colab_fp8_bench.py
    colab stop -s bench-fp8
"""

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")

RUNNER = """
import json, sys, time
sys.path.insert(0, "/content/bozkurt_test/src")
sys.path.insert(0, "/content/bozkurt_test")
import torch
from torch.nn import functional as F
from bozkurt.config import get_model_config
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import chunked_cross_entropy

mode = sys.argv[1]
use_compile = sys.argv[2] == "1"
torch.manual_seed(41)
config = get_model_config("50m")
model = CausalTransformer(config).cuda()
if mode == "fp8":
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    convert_to_float8_training(model, config=Float8LinearConfig())
if use_compile:
    model = torch.compile(model)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
ids = torch.randint(0, config.vocab_size, (12, 1025), device="cuda")
inputs, targets = ids[:, :-1], ids[:, 1:]

def step():
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(inputs)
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
elapsed = time.time() - start
print("RESULT_JSON:" + json.dumps({
    "mode": mode, "compile": use_compile, "final_loss": loss,
    "tokens_per_second": 20 * 12 * 1024 / elapsed,
    "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
}))
"""


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "src").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torchao"], check=True)
    import torch

    print("device:", torch.cuda.get_device_name(0), flush=True)
    for mode in ("bf16", "fp8"):
        for compile_flag in ("0", "1"):
            proc = subprocess.run(
                [sys.executable, "-c", RUNNER, mode, compile_flag],
                capture_output=True,
                text=True,
            )
            line = next(
                (item for item in proc.stdout.splitlines() if item.startswith("RESULT_JSON:")),
                "",
            )
            if line:
                print(mode, "compile=" + compile_flag, "->", line[len("RESULT_JSON:"):], flush=True)
            else:
                tail = (proc.stderr.strip().splitlines() or ["?"])[-1]
                print(mode, compile_flag, "HATA:", tail[:300], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
