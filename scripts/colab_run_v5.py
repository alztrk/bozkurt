"""Colab A100: 150M v5 kosusu (Hybrid FP + NorMuon cubic, arka plan nohup).

On kosul: /content/bozkurt_test (kod), /content/data50m4 (6.47B unique), liger.
[Hedef: 35000 adim x 65536 token = 2.29B token (~15 tok/parametre; butce-guvenli
Chinchilla alti). Tam kosu bakiyeyi asacagi icin 2.5B yerine 2.29B secildi.]
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
DATA_DIR = Path("/content/data50m4")
CKPT = Path("/content/checkpoints/bozkurt-150m-v5.pt")
PID_FILE = Path("/content/train_v5.pid")
LOG_FILE = Path("/content/train_v5.log")


def main() -> int:
    if PID_FILE.exists():
        pid = PID_FILE.read_text().strip()
        alive = subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0
        print(f"mevcut pid={pid} alive={alive}", flush=True)
        if alive:
            return 0
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run([sys.executable, "-c", "import liger_kernel"], capture_output=True)
    if probe.returncode:
        print("liger-kernel kuruluyor...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "liger-kernel"], check=True)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    cmd = [
        sys.executable, "-m", "bozkurt.train",
        "--data", str(DATA_DIR),
        "--output", str(CKPT),
        "--model-size", "150m",
        "--steps", "35000",
        "--batch-size", "32",
        "--sequence-length", "2048",
        "--learning-rate", "3e-4",
        "--warmup-steps", "100",
        "--hybrid-fp",
        "--optimizer", "normuon",
        "--muon-lr", "0.002",
        "--muon-ns", "cubic",
        "--compile",
        "--fused-ce",
        "--eval-interval", "1000",
        "--checkpoint-interval", "2000",
    ]
    with open(LOG_FILE, "ab") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env, start_new_session=True)
    PID_FILE.write_text(str(proc.pid))
    print(f"v5 baslatildi pid={proc.pid} log={LOG_FILE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
