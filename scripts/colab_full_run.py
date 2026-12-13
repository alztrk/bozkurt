"""Colab A100'de 50M tam kosuyu arka planda (nohup) baslatir; pid kaydeder.

On kosul: /content/bozkurt_test (kod), /content/data50m (veri), liger kurulu.
Tam kosu: 16676 adim x 65536 token = 1,093 milyar token (2 epoch onerisi).
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
DATA_DIR = Path("/content/data50m")
CKPT = Path("/content/checkpoints/bozkurt-50m.pt")
PID_FILE = Path("/content/train_full.pid")
LOG_FILE = Path("/content/train_full.log")


def main() -> int:
    if PID_FILE.exists():
        pid = PID_FILE.read_text().strip()
        alive = subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0
        print(f"mevcut pid={pid} alive={alive}", flush=True)
        if alive:
            return 0
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    cmd = [
        sys.executable, "-m", "bozkurt.train",
        "--data", str(DATA_DIR),
        "--output", str(CKPT),
        "--model-size", "50m",
        "--steps", "16676",
        "--batch-size", "32",
        "--sequence-length", "2048",
        "--learning-rate", "3e-4",
        "--warmup-steps", "100",
        "--compile",
        "--fused-ce",
        "--eval-interval", "500",
        "--checkpoint-interval", "500",
    ]
    with open(LOG_FILE, "ab") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log, env=env, start_new_session=True)
    PID_FILE.write_text(str(proc.pid))
    print(f"baslatildi pid={proc.pid} log={LOG_FILE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
