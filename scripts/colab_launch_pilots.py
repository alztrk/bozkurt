"""Colab A100: pilot kuyrugunu (pilots_worker.py) ayrik oturumda baslatir."""

import subprocess
import sys
from pathlib import Path

WORKER = Path("/content/pilots_worker.py")
LOG_FILE = Path("/content/pilots.log")
PID_FILE = Path("/content/pilots.pid")


def main() -> int:
    if PID_FILE.exists():
        pid = PID_FILE.read_text().strip()
        alive = subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0
        print(f"mevcut pid={pid} alive={alive}", flush=True)
        if alive:
            return 0
    with open(LOG_FILE, "ab") as log:
        proc = subprocess.Popen(
            [sys.executable, str(WORKER)],
            stdout=log, stderr=log, start_new_session=True,
        )
    PID_FILE.write_text(str(proc.pid))
    print(f"pilot kuyrugu baslatildi pid={proc.pid} log={LOG_FILE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
