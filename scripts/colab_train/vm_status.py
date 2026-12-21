"""VM'deki egitim durumunu JSON olarak yazar (kisa exec cagrisi icin)."""
import json
import os
import re
from pathlib import Path

WORK = Path("/content/work")
STATE = WORK / "state.json"
TRAIN_LOG = WORK / "train.log"
MIRROR = WORK / "mirror"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> int:
    state = {}
    if STATE.exists():
        try:
            state = json.loads(STATE.read_text())
        except Exception:
            state = {}
    pid = state.get("pid")
    running = bool(pid) and alive(int(pid))
    total = int(state.get("steps", 0))

    step = 0
    if MIRROR.is_dir():
        for path in MIRROR.glob("*-step*.pt"):
            match = re.search(r"step(\d+)", path.name)
            if match:
                step = max(step, int(match.group(1)))

    tail = []
    if TRAIN_LOG.exists():
        tail = TRAIN_LOG.read_text(errors="replace").splitlines()[-50:]

    done = (not running) and total > 0 and step >= total
    payload = {
        "gpu": state.get("gpu"),
        "running": running,
        "pid": pid,
        "step": step,
        "total_steps": total,
        "tokens": step * int(state.get("per_step", 4096)),
        "done": done,
        "needs_relaunch": (not running) and not done,
        "tail": tail,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
