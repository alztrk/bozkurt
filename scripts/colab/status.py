"""Colab egitim durumu yoklayici (v1-v5 tek birlestirilmis betik).

Eski kopya betiklerin (colab_train_status, colab_v2..v5_status) yerini alir.

Kullanim:
    python scripts/colab/status.py --run v5
    python scripts/colab/status.py --pid-file /content/train.pid \
        --metrics /content/work/300m_max.metrics.jsonl --log-file /content/work/train_max.log
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

RUN_PRESETS: dict[str, dict[str, str]] = {
    "v1": {
        "pid": "/content/train_full.pid",
        "metrics": "/content/checkpoints/bozkurt-50m.metrics.jsonl",
        "log": "/content/train_full.log",
    },
    "v2": {
        "pid": "/content/train_v2.pid",
        "metrics": "/content/checkpoints/bozkurt-50m-v2.metrics.jsonl",
        "log": "/content/train_v2.log",
    },
    "v3": {
        "pid": "/content/train_v3.pid",
        "metrics": "/content/checkpoints/bozkurt-50m-v3.metrics.jsonl",
        "log": "/content/train_v3.log",
    },
    "v4": {
        "pid": "/content/train_v4.pid",
        "metrics": "/content/checkpoints/bozkurt-50m-v4.metrics.jsonl",
        "log": "/content/train_v4.log",
    },
    "v5": {
        "pid": "/content/train_v5.pid",
        "metrics": "/content/checkpoints/bozkurt-150m-v5.metrics.jsonl",
        "log": "/content/train_v5.log",
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", choices=sorted(RUN_PRESETS), default="v5",
                        help="Hazir kosu profili (ozel yollarla ezilebilir)")
    parser.add_argument("--pid-file", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--tail", type=int, default=3)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    preset = RUN_PRESETS[args.run]
    pid_file = args.pid_file or Path(preset["pid"])
    metrics_file = args.metrics or Path(preset["metrics"])
    log_file = args.log_file or Path(preset["log"])

    if pid_file.exists():
        pid = pid_file.read_text(encoding="utf-8").strip()
        alive = subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0
        print(f"pid={pid} alive={alive}", flush=True)
    else:
        print(f"pid dosyasi yok: {pid_file}", flush=True)

    if metrics_file.exists():
        lines = metrics_file.read_text(encoding="utf-8", errors="replace").splitlines()
        print(f"metrics satiri: {len(lines)}", flush=True)
        for line in lines[-args.tail:]:
            print(line, flush=True)
    elif log_file.exists() and log_file.stat().st_size:
        tail = log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-(args.tail + 2):]
        print("--- log ---", flush=True)
        for line in tail:
            print(line, flush=True)
    else:
        print(f"metrics/log henuz yok ({metrics_file})", flush=True)

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
         "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    if smi.returncode == 0:
        print("gpu:", smi.stdout.strip(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
