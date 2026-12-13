"""Colab A100: esit-token (131M) sifirdan pilot matrisi + seq2048 eval.

Kollar (hepsi 2000 adim x 65536 token, cosine ayni; eski data50m uzerinde
base pilotuyla karsilastirilabilir):
- base:        fp, seq2048, b32, lr3e-4 (mevcut tarif; varsa atlanir)
- hybrid2048:  Hybrid FP (lokal GQA4+pencere, global MHA8), seq2048
- hlt2048:     HLT fp (latentli), seq2048
- base_asym2:  base govde + asym2 ternary, seq2048

Kullanim:
    colab exec -s bench-a100 --timeout 1800 -f scripts/colab_pilots.py
"""

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")
DATA = Path("/content/data50m")
CKPT_DIR = Path("/content/checkpoints")

ARMS = [
    ("base", ["--batch-size", "32", "--sequence-length", "2048", "--learning-rate", "3e-4"]),
    ("hybrid2048", ["--hybrid-fp", "--batch-size", "32", "--sequence-length", "2048", "--learning-rate", "3e-4"]),
    ("hlt2048", ["--hlt", "--batch-size", "32", "--sequence-length", "2048", "--learning-rate", "3e-4"]),
    (
        "base_asym2",
        ["--ternary", "--quant-scheme", "asym2", "--quant-ratio", "0.2",
         "--batch-size", "32", "--sequence-length", "2048", "--learning-rate", "3e-4"],
    ),
]


def main() -> int:
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, extra in ARMS:
        ckpt = CKPT_DIR / f"pilot-{name}.pt"
        if ckpt.exists():
            print(f"=== ARM {name} (mevcut checkpoint, egitim atlandi) ===", flush=True)
            train_ok = True
        else:
            train_ok = False
        cmd = [
            sys.executable, "-m", "bozkurt.train",
            "--data", str(DATA), "--output", str(ckpt),
            "--model-size", "50m", "--steps", "2000",
            "--warmup-steps", "100", "--compile", "--fused-ce",
            "--eval-interval", "500", "--checkpoint-interval", "1000",
            *extra,
        ]
        if not train_ok:
            print(f"=== ARM {name} ===", flush=True)
            proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
            if proc.returncode:
                print(proc.stdout[-2000:], flush=True)
                print(proc.stderr[-2000:], flush=True)
                results[name] = {"error": proc.returncode}
                continue
        # Eval taze subprocess'te (kernel modul cache'i eski kalabilir).
        import re

        eval_proc = subprocess.run(
            [sys.executable, "-m", "bozkurt.evaluate", str(ckpt),
             "--data", str(DATA), "--sequence-lengths", "2048",
             "--batches", "12", "--batch-size", "16"],
            env=env, text=True, capture_output=True,
        )
        match = re.search(r"loss=([0-9.]+)", eval_proc.stdout)
        if not match:
            print(eval_proc.stdout[-1000:], eval_proc.stderr[-1000:], flush=True)
            results[name] = {"error": "eval-parse"}
            continue
        eval2048 = float(match.group(1))
        metrics = ckpt.with_suffix(".metrics.jsonl")
        last_val = None
        tps = None
        for line in metrics.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") == "validation":
                last_val = rec["validation_loss"]
            if rec.get("event") == "train":
                tps = rec.get("tokens_per_second")
        results[name] = {"eval2048_loss": eval2048, "train_validation": last_val, "tps": tps}
        print(f"RESULT {name}: eval2048={eval2048:.4f} train_val={last_val} tps={tps}", flush=True)
    print("ALL_RESULTS_JSON:" + json.dumps(results), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
