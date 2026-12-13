"""Colab'da FP8 varyantlari: LR, derleme sirasi, config alanlari, manuel autocast.

Kullanim:
    colab new -s bench-fp8var --gpu L4
    colab upload -s bench-fp8var bozkurt_test.zip /content/bozkurt_test.zip
    colab exec -s bench-fp8var --timeout 1800 -f scripts/colab_fp8_variants.py
    colab stop -s bench-fp8var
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

variant = sys.argv[1]
torch.manual_seed(41)
config = get_model_config("50m")
model = CausalTransformer(config).cuda()
lr = 3e-4
autocast_dtype = torch.bfloat16
if variant == "eager":
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    convert_to_float8_training(model, config=Float8LinearConfig())
elif variant == "compile_lr1e4":
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    convert_to_float8_training(model, config=Float8LinearConfig())
    model = torch.compile(model)
    lr = 1e-4
elif variant == "compile_lr3e5":
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    convert_to_float8_training(model, config=Float8LinearConfig())
    model = torch.compile(model)
    lr = 3e-5
elif variant == "compile_then_convert":
    model = torch.compile(model)
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    convert_to_float8_training(model, config=Float8LinearConfig())
elif variant == "compile_precompute":
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    try:
        cfg = Float8LinearConfig(precompute_fp8_output=True)
    except TypeError:
        cfg = Float8LinearConfig()
        print("NOTICE: precompute_fp8_output alani yok, varsayilan config kullanildi", flush=True)
    convert_to_float8_training(model, config=cfg)
    model = torch.compile(model)
elif variant == "manual_fp8_autocast":
    autocast_dtype = torch.float8_e4m3fn
else:
    raise SystemExit(f"bilinmeyen varyant: {variant}")

optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=True)
ids = torch.randint(0, config.vocab_size, (12, 1025), device="cuda")
inputs, targets = ids[:, :-1], ids[:, 1:]

def step():
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=autocast_dtype):
        logits = model(inputs)
        loss = chunked_cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    return float(loss.item())

model.train()
losses = []
start = time.time()
for i in range(25):
    losses.append(step())
torch.cuda.synchronize()
print("RESULT_JSON:" + json.dumps({
    "variant": variant, "lr": lr, "losses": [round(x, 3) for x in losses],
    "tokens_per_second": 25 * 12 * 1024 / max(time.time() - start, 1e-9),
}))
"""


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "src").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torchao"], check=True)
    import torch

    print("device:", torch.cuda.get_device_name(0), flush=True)
    for variant in ("eager", "compile_lr1e4", "compile_lr3e5", "compile_precompute", "compile_then_convert", "manual_fp8_autocast"):
        proc = subprocess.run(
            [sys.executable, "-c", RUNNER, variant],
            capture_output=True,
            text=True,
        )
        line = next(
            (item for item in proc.stdout.splitlines() if item.startswith("RESULT_JSON:")),
            "",
        )
        notice = next(
            (item for item in proc.stdout.splitlines() if item.startswith("NOTICE:")),
            "",
        )
        if notice:
            print(variant, notice, flush=True)
        if line:
            print(variant, "->", line[len("RESULT_JSON:"):], flush=True)
        else:
            tail = (proc.stderr.strip().splitlines() or ["?"])[-1]
            print(variant, "HATA:", tail[:300], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
