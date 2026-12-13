"""Colab A100'de seq2048/bbuyuk batch compiled+Liger olcumu."""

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

seq_len, batch = int(sys.argv[1]), int(sys.argv[2])
torch.manual_seed(41)
config = get_model_config("50m")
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
for _ in range(8):
    loss = step()
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
start = time.time()
for _ in range(20):
    loss = step()
torch.cuda.synchronize()
print("RESULT_JSON:" + json.dumps({
    "seq": seq_len, "batch": batch, "final_loss": loss,
    "tokens_per_second": 20 * batch * seq_len / (time.time() - start),
    "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
}))
"""


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "src").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    import torch

    print("device:", torch.cuda.get_device_name(0), flush=True)
    for seq, batch in ((2048, 8), (2048, 16), (2048, 32), (1024, 32)):
        proc = subprocess.run(
            [sys.executable, "-c", RUNNER, str(seq), str(batch)],
            capture_output=True,
            text=True,
        )
        line = next(
            (i for i in proc.stdout.splitlines() if i.startswith("RESULT_JSON:")),
            "",
        )
        if line:
            print("seq", seq, "b", batch, "->", line[len("RESULT_JSON:"):], flush=True)
        else:
            tail = (proc.stderr.strip().splitlines() or ["?"])[-1]
            print("seq", seq, "b", batch, "HATA:", tail[:300], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
