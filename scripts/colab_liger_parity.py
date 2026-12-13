"""Colab'da compiled-logits vs compiled-Liger kayip paritesi + hiz olcumu."""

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

mode = sys.argv[1]
seq_len = int(sys.argv[2])
batch = int(sys.argv[3])
torch.manual_seed(41)
config = get_model_config("50m")
model = CausalTransformer(config).cuda()
compiled = torch.compile(model)
trunk = torch.compile(lambda ids: model._run_trunk(ids, None, 0, False, None)[0]) if mode == "liger" else None
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
ids = torch.randint(0, config.vocab_size, (batch, seq_len + 1), device="cuda")
inputs, targets = ids[:, :-1], ids[:, 1:]
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

def step():
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if mode == "liger":
            hidden = trunk(inputs)
            loss = liger_fused_linear_cross_entropy(
                hidden.reshape(-1, hidden.shape[-1]),
                model.token_embedding.weight,
                targets.reshape(-1),
            )
        else:
            logits = compiled(inputs)
            loss = chunked_cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    return float(loss.item())

model.train()
losses = []
start = time.time()
for i in range(200):
    losses.append(step())
torch.cuda.synchronize()
elapsed = time.time() - start
print("RESULT_JSON:" + json.dumps({
    "mode": mode, "seq": seq_len, "batch": batch,
    "losses": [round(losses[i], 4) for i in (0, 49, 99, 199)],
    "tokens_per_second": 200 * batch * seq_len / elapsed,
}))
"""


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "src").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "liger-kernel"], check=True)
    for mode, seq, batch in [
        ("logits", 1024, 12),
        ("liger", 1024, 12),
        ("liger", 2048, 8),
    ]:
        proc = subprocess.run(
            [sys.executable, "-c", RUNNER, mode, str(seq), str(batch)],
            capture_output=True,
            text=True,
        )
        line = next(
            (item for item in proc.stdout.splitlines() if item.startswith("RESULT_JSON:")),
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
