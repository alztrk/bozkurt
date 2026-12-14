"""Colab A100: NorMuon hizli pilotu (v2 ana kosu ile paralel, b8 kucuk ayak izi).

Iki kol da sifirdan, 4000 adim x 16384 token = 65,5M token, seq2048:
- adam_b8:     AdamW lr3e-4 (kontrol)
- normuon_b8:  NorMuon (matris lr0.02) + AdamW yardimci lr3e-4
Eval: her kol icin seq2048 document-mode (subprocess, b8).
"""

import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")
DATA = Path("/content/data50m")
CKPT_DIR = Path("/content/checkpoints")

ARMS = [
    ("adam_b8", []),
    ("normuon_b8", ["--optimizer", "normuon", "--muon-lr", "0.002"]),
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
        if ckpt.exists() and name == "adam_b8":
            print(f"=== ARM {name} (mevcut checkpoint, atlandi) ===", flush=True)
            results[name] = {"eval2048_loss": 3.4414, "note": "onceki kosu"}
            continue
        print(f"=== ARM {name} ===", flush=True)
        cmd = [
            sys.executable, "-m", "bozkurt.train",
            "--data", str(DATA), "--output", str(ckpt),
            "--model-size", "50m", "--steps", "4000",
            "--batch-size", "8", "--sequence-length", "2048",
            "--learning-rate", "3e-4", "--warmup-steps", "100",
            "--compile", "--fused-ce",
            "--eval-interval", "1000", "--checkpoint-interval", "2000",
            *extra,
        ]
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        if proc.returncode:
            print(proc.stdout[-1500:], flush=True)
            print(proc.stderr[-1500:], flush=True)
            results[name] = {"error": proc.returncode}
            continue
        eval_proc = subprocess.run(
            [sys.executable, "-m", "bozkurt.evaluate", str(ckpt),
             "--data", str(DATA), "--sequence-lengths", "2048",
             "--batches", "20", "--batch-size", "8"],
            env=env, text=True, capture_output=True,
        )
        match = re.search(r"loss=([0-9.]+)", eval_proc.stdout)
        eval_loss = float(match.group(1)) if match else None
        results[name] = {"eval2048_loss": eval_loss}
        print(f"RESULT {name}: eval2048={eval_loss}", flush=True)
        if not match:
            print(eval_proc.stdout[-800:], eval_proc.stderr[-800:], flush=True)
    print("ALL_RESULTS_JSON:" + json.dumps(results), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
