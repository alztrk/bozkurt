"""Colab A100: buyuk batch olcumu (seq2048/b64, seq4096/b32) base vs HLT-flex."""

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
from dataclasses import replace
from bozkurt.config import get_hlt_config, get_model_config
from bozkurt.model.transformer import CausalTransformer

mode = sys.argv[1]
seq_len, batch = int(sys.argv[2]), int(sys.argv[3])
torch.manual_seed(41)
base_cfg = get_model_config("50m") if mode == "base" else get_hlt_config("50m", window_backend="flex")
config = replace(base_cfg, max_seq_len=seq_len)
model = CausalTransformer(config).cuda()
trunk = torch.compile(lambda ids: model._run_trunk(ids, None, 0, False, None)[0])
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
ids = torch.randint(0, config.vocab_size, (batch, seq_len + 1), device="cuda")
inputs, targets = ids[:, :-1], ids[:, 1:]

def step():
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = trunk(inputs)
        loss = liger_fused_linear_cross_entropy(
            hidden.reshape(-1, hidden.shape[-1]),
            model.token_embedding.weight,
            targets.reshape(-1),
        )
    loss.backward()
    optimizer.step()
    return float(loss.item())

model.train()
loss = 0.0
for _ in range(6):
    loss = step()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
start = time.time()
for _ in range(15):
    loss = step()
torch.cuda.synchronize()
print("RESULT_JSON:" + json.dumps({
    "mode": mode, "seq": seq_len, "batch": batch, "final_loss": loss,
    "tokens_per_second": 15 * batch * seq_len / (time.time() - start),
    "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
}))
"""


def main() -> int:
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    import torch

    print("device:", torch.cuda.get_device_name(0), flush=True)
    for mode in ("base", "hlt_flex"):
        for seq, batch in ((2048, 64), (4096, 32)):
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
                print(mode, seq, batch, "HATA:", tail[:400], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
