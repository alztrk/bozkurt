"""Colab'da Liger fused CE deneyi: eager vs compiled-trunk + liger.

Kullanim:
    colab new -s bench-liger --gpu L4
    colab upload -s bench-liger bozkurt_test.zip /content/bozkurt_test.zip
    colab exec -s bench-liger --timeout 1800 -f scripts/colab_liger_bench.py
    colab stop -s bench-liger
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
from bozkurt.config import get_model_config
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import chunked_cross_entropy

mode = sys.argv[1]  # eager_logits | eager_liger | compiled_liger
torch.manual_seed(41)
config = get_model_config("50m")
model = CausalTransformer(config).cuda()
if mode == "compiled_liger":
    def trunk_fn(ids):
        return model._run_trunk(ids, None, 0, False, None)[0]
    trunk = torch.compile(trunk_fn)
else:
    trunk = None
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
ids = torch.randint(0, config.vocab_size, (12, 1025), device="cuda")
inputs, targets = ids[:, :-1], ids[:, 1:]

def liger_loss(hidden):
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
    return liger_fused_linear_cross_entropy(
        hidden.reshape(-1, hidden.shape[-1]),
        model.token_embedding.weight,
        targets.reshape(-1),
    )

def step():
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if mode == "eager_logits":
            logits = model(inputs)
            loss = chunked_cross_entropy(logits, targets)
        elif mode == "eager_liger":
            hidden = model.hidden_states(inputs)
            loss = liger_loss(hidden)
        else:
            hidden = trunk(inputs)
            loss = liger_loss(hidden)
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


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "src").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "liger-kernel"], check=True)
    import torch

    print("device:", torch.cuda.get_device_name(0), flush=True)
    for mode in ("eager_logits", "eager_liger", "compiled_liger"):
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
