"""Colab A100 v2 kosu durumu: pid, son metrikler, GPU."""

import subprocess
from pathlib import Path

PID_FILE = Path("/content/train_v2.pid")
METRICS = Path("/content/checkpoints/bozkurt-50m-v2.metrics.jsonl")
LOG_FILE = Path("/content/train_v2.log")


def main() -> int:
    if PID_FILE.exists():
        pid = PID_FILE.read_text().strip()
        alive = subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0
        print(f"pid={pid} alive={alive}", flush=True)
    if METRICS.exists():
        lines = METRICS.read_text(encoding="utf-8").splitlines()
        print(f"metrics satiri: {len(lines)}", flush=True)
        for line in lines[-3:]:
            print(line, flush=True)
    elif LOG_FILE.exists():
        tail = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
        print("--- log ---", flush=True)
        for line in tail:
            print(line, flush=True)
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
         "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    print("gpu:", smi.stdout.strip(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
