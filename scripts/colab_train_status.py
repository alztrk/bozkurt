"""Colab A100 egitim durumu: pid canli mi, son metrikler, GPU ozeti."""

import subprocess
from pathlib import Path

PID_FILE = Path("/content/train_full.pid")
METRICS = Path("/content/checkpoints/bozkurt-50m.metrics.jsonl")
LOG_FILE = Path("/content/train_full.log")


def main() -> int:
    if PID_FILE.exists():
        pid = PID_FILE.read_text().strip()
        alive = subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0
        print(f"pid={pid} alive={alive}", flush=True)
    else:
        print("pid dosyasi yok", flush=True)
    if METRICS.exists():
        lines = METRICS.read_text(encoding="utf-8").splitlines()
        print(f"metrics satiri: {len(lines)}", flush=True)
        for line in lines[-3:]:
            print(line, flush=True)
    else:
        print("metrics henuz yok", flush=True)
    if LOG_FILE.exists() and LOG_FILE.stat().st_size:
        tail = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()[-5:]
        print("--- log kuyrugu ---", flush=True)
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
