"""Colab'da HLT G1 hiz olcumu: mevcut vs HLT-mask vs HLT-flex (ayri surecler).

Kullanim:
    colab exec -s bench-a100 --timeout 1800 -f scripts/colab_hlt_bench.py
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
from bozkurt.config import get_hlt_config, get_model_config
from bozkurt.model.transformer import CausalTransformer
from bozkurt.train import chunked_cross_entropy

mode = sys.argv[1]
seq_len, batch = int(sys.argv[2]), int(sys.argv[3])
torch.manual_seed(41)
if mode == "base":
    config = get_model_config("50m")
elif mode == "hlt_mask":
    config = get_hlt_config("50m", window_backend="mask")
elif mode == "hlt_flex":
    config = get_hlt_config("50m", window_backend="flex")
elif mode == "hlt_flex_ternary":
    config = get_hlt_config("50m", ternary=True, window_backend="flex")
else:
    raise SystemExit(f"bilinmeyen mod: {mode}")
model = CausalTransformer(config).cuda()
compiled = torch.compile(model)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
ids = torch.randint(0, config.vocab_size, (batch, seq_len + 1), device="cuda")
inputs, targets = ids[:, :-1], ids[:, 1:]

def step():
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = compiled(inputs)
        loss = chunked_cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    return float(loss.item())

model.train()
loss = 0.0
for _ in range(8):
    loss = step()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
start = time.time()
for _ in range(20):
    loss = step()
torch.cuda.synchronize()
print("RESULT_JSON:" + json.dumps({
    "mode": mode, "seq": seq_len, "batch": batch, "final_loss": loss,
    "tokens_per_second": 20 * batch * seq_len / (time.time() - start),
    "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
}))
"""


def main() -> int:
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    import torch

    print("device:", torch.cuda.get_device_name(0), flush=True)
    for mode in ("base", "hlt_mask", "hlt_flex", "hlt_flex_ternary"):
        for seq, batch in ((2048, 32), (2048, 16)):
            proc = subprocess.run(
                [sys.executable, "-c", RUNNER, mode, str(seq), str(batch)],
                capture_output=True,
                text=True,
            )
            line = next(
                (i for i in proc.stdout.splitlines() if i.startswith("RESULT_JSON:")),
                "",
            )
            if line:
                print(mode, seq, batch, "->", line[len("RESULT_JSON:"):], flush=True)
            else:
                tail = (proc.stderr.strip().splitlines() or ["?"])[-1]
                print(mode, seq, batch, "HATA:", tail[:300], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
