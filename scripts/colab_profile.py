"""Colab A100 gercek egitim yolu profili: derlenmis govde + Liger + clip + optimizer.

Kullanim:
    colab exec -s bench-a100 --timeout 1800 -f scripts/colab_profile.py
"""

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")

RUNNER = """
import sys, time
sys.path.insert(0, "/content/bozkurt_test/src")
sys.path.insert(0, "/content/bozkurt_test")
import torch
from bozkurt.config import get_model_config
from bozkurt.model.transformer import CausalTransformer

torch.manual_seed(41)
config = get_model_config("50m")
model = CausalTransformer(config).cuda()
trunk = torch.compile(lambda ids: model._run_trunk(ids, None, 0, False, None)[0])
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
ids = torch.randint(0, config.vocab_size, (32, 2049), device="cuda")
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
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach())

model.train()
for _ in range(15):
    step()
torch.cuda.synchronize()
start = time.time()
for _ in range(30):
    step()
torch.cuda.synchronize()
print(f"PROFILE_BENCH tok/sn: {30*32*2048/(time.time()-start):.0f}", flush=True)
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    for _ in range(10):
        step()
    torch.cuda.synchronize()
print(prof.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=25))
print("--- CPU ---")
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
"""


def main() -> int:
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    proc = subprocess.run([sys.executable, "-c", RUNNER], text=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
