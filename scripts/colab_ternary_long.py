"""Colab A100: duz asym2 uzun pilotu (anneal ilk %25'te biter, geri kalan tam nicemli).

Teshis pilotunda (2000 adim) duz asym2+anneal1000 FP base'e +0.09 idi; burada
8000 adim kosularak tam-nicemli egitim kisminin uzamasiyla farkin kapanip
kapanmadigi olculur. Sonunda deadzone (sifir-band) orani ve goreceli MSE raporlanir.

On kosul: /content/bozkurt_test (kod), /content/data50m4 (veri), liger.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
DATA_DIR = Path("/content/data50m4")
OUT_DIR = Path("/content/ternary-long")
STEPS = 8000
ANNEAL = 2000


def validations_of(ckpt: Path) -> list:
    metrics = ckpt.with_name(ckpt.stem + ".metrics.jsonl")
    rows = []
    if metrics.exists():
        for line in metrics.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") == "validation":
                rows.append((rec["step"], round(rec["validation_loss"], 4)))
    return rows


def deadzone_stats(ckpt: Path) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    import torch

    from bozkurt.evaluate import load_model
    from bozkurt.model.ternary import QuantizedLinear, quantize_weight

    model, _ = load_model(ckpt, torch.device("cpu"))
    total = zero = 0
    sq_err = sq_w = 0.0
    for module in model.modules():
        if not isinstance(module, QuantizedLinear):
            continue
        src = getattr(module, "ema_weight", module.weight).detach().float()
        q = quantize_weight(src, module.scheme, module.ratio, module.penalty)
        zero += int((q == 0).sum().item())
        total += src.numel()
        sq_err += float(((src - q) ** 2).sum().item())
        sq_w += float((src ** 2).sum().item())
    print(f"DEADZONE {ckpt.name}: sifir-orani={zero/total:.4f} "
          f"goreceli-MSE={sq_err/max(sq_w,1e-30):.4f}", flush=True)
    del model


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run([sys.executable, "-c", "import liger_kernel"], capture_output=True)
    if probe.returncode:
        print("liger-kernel kuruluyor...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "liger-kernel"], check=True)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    ckpt = OUT_DIR / "pilot-asym2-anneal2000-8000.pt"
    cmd = [
        sys.executable, "-m", "bozkurt.train",
        "--data", str(DATA_DIR), "--output", str(ckpt),
        "--model-size", "50m", "--steps", str(STEPS),
        "--batch-size", "32", "--sequence-length", "2048",
        "--learning-rate", "3e-4", "--warmup-steps", "100",
        "--compile", "--fused-ce",
        "--eval-interval", "1000", "--checkpoint-interval", "100000",
        "--ternary", "--quant-scheme", "asym2",
        "--quant-anneal-steps", str(ANNEAL),
    ]
    print("BASLIYOR: asym2-anneal2000-8000", flush=True)
    t0 = time.time()
    with open(OUT_DIR / "pilot-asym2-anneal2000-8000.log", "ab") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    print(f"BITTI rc={rc} sure={time.time()-t0:.1f}s validasyonlar={validations_of(ckpt)}", flush=True)
    if rc == 0 and ckpt.exists():
        deadzone_stats(ckpt)
    print("TERNARY_LONG_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
