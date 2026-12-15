"""Colab A100: v5 (FP) bitince 150M ternary kosusunu otomatik baslatan zincir.

Gerekce (olculdu): duz asym2 + anneal ilk %25'te biten tarif, 2000 adimlik
pilotta FP base'e +0.09 nat farkla yaklasiyordu; ternary++ paketi geride kaldi.
Kabul edilen kayip karsiliginda agirliklar ~1.58-bit ile tutulur (~10x kucuk).
Oturum kapatilmaz; zincir v5 pid'i olene kadar bekler, sonra ternary kosuyu baslatir.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
V5_PID_FILE = Path("/content/train_v5.pid")
PID_FILE = Path("/content/train_ternary.pid")
LOG_FILE = Path("/content/train_ternary.log")
CHAIN_LOG = Path("/content/chain_ternary.log")


def train_cmd() -> list:
    return [
        sys.executable, "-m", "bozkurt.train",
        "--data", "/content/data50m4",
        "--output", "/content/checkpoints/bozkurt-150m-ternary.pt",
        "--model-size", "150m",
        "--steps", "35000",
        "--batch-size", "32",
        "--sequence-length", "2048",
        "--learning-rate", "3e-4",
        "--warmup-steps", "100",
        "--hybrid-fp",
        "--ternary",
        "--quant-scheme", "asym2",
        "--quant-anneal-steps", "8750",
        "--optimizer", "normuon",
        "--muon-lr", "0.002",
        "--muon-ns", "cubic",
        "--compile",
        "--fused-ce",
        "--eval-interval", "1000",
        "--checkpoint-interval", "2000",
    ]


def worker() -> int:
    import os
    import time

    def log(msg: str) -> None:
        with open(CHAIN_LOG, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")

    log("zincir basladi; v5 bekleniyor")
    if V5_PID_FILE.exists():
        v5_pid = V5_PID_FILE.read_text().strip()
        while subprocess.run(["kill", "-0", v5_pid], capture_output=True).returncode == 0:
            time.sleep(60)
        log(f"v5 pid={v5_pid} bitti; ternary baslatiliyor")
    else:
        log("v5 pid dosyasi yok; ternary dogrudan baslatiliyor")
    Path("/content/checkpoints").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    with open(LOG_FILE, "ab") as log_fh:
        proc = subprocess.Popen(train_cmd(), stdout=log_fh, stderr=log_fh,
                                env=env, start_new_session=True)
    PID_FILE.write_text(str(proc.pid))
    log(f"ternary baslatildi pid={proc.pid}")
    print(f"ternary zinciri: pid={proc.pid}", flush=True)
    return 0


def main() -> int:
    if "--worker" in sys.argv:
        return worker()
    if PID_FILE.exists():
        pid = PID_FILE.read_text().strip()
        alive = subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0
        print(f"mevcut ternary pid={pid} alive={alive}", flush=True)
        if alive:
            return 0
    with open(CHAIN_LOG, "ab") as log:
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__)) if "__file__" in dir() else
             "/content/bozkurt_test/scripts/colab_chain_ternary.py", "--worker"],
            stdout=log, stderr=log, start_new_session=True)
    print(f"zincir watcher baslatildi pid={proc.pid} log={CHAIN_LOG}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
