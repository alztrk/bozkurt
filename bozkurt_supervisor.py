"""Bozkurt 300M Supervisor (SSH izleme + gercek CU + Rich dashboard + loss grafigi).

Mimarisi:
  - Izleme      : `colab ssh -s <SESSION> -- python3 -c ...` (Jupyter kernel'ini kullanmaz;
                  mevcut keep-alive kernel BUSY kalsa bile 1-2 saniyede yanit verir.)
  - CU takibi   : `colab usage` ile gercek hesap bakiyesi ve saatlik tuketim hizi.
  - Kurtarma    : Yalnizca `colab sessions` oturumun gercekten dustugunu art arda
                  dogruladiginda tetiklenir (asla SSH/exec timeout'undan degil).
  - Yedekleme   : HF -> SHA256 dogrulama -> Google Drive arsivleme ve HF budama.

Kullanim:
  python3 bozkurt_supervisor.py                 # canli Rich dashboard (varsayilan)
  python3 bozkurt_supervisor.py --once --no-hf  # tek tur canli durum ciktisi
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import urllib.request

from huggingface_hub import HfApi, hf_hub_download
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# === AYARLAR ===
SESSION = "a100-web"
HF_TOKEN_FILE = "/mnt/c/Users/agnes/.cache/huggingface/token"
HF_REPO_ID = "alztrk/bozkurt-work"
HF_BRANCH = "main"
REPO_PATH = "/mnt/d/projects/bozkurt"
LOCAL_DIR = "/mnt/d/bozkurt_ckpts"
STATE_FILE = os.path.join(LOCAL_DIR, "supervisor_state.json")
PIPELINE_STATE_FILE = os.path.join(LOCAL_DIR, "drive_pipeline_state.json")
VM_LAUNCHER = "/tmp/vm_launch_300m.py"
METRICS_REMOTE_PATH = "/content/work/300m_max.metrics.jsonl"
UPLOADER_LOG_REMOTE_PATH = "/content/work/uploader.log"
MIRROR_REMOTE_DIR = "/content/work/mirror"

G_DRIVE_OVERRIDE = ""
VOCAB_REL = "data/v6_tokenizer/final_bpe_16k.vocab"

TOTAL_STEPS = 125_000
TOKENS_PER_STEP = 64 * 1024  # 65.536 token/adim
POLL_INTERVAL = 25           # SSH durum ornekleme araligi (saniye)
SSH_TIMEOUT = 25             # Tek SSH cagrisi zaman asimi (saniye)
USAGE_CHECK_INTERVAL = 300   # `colab usage` kontrol araligi (saniye)
HF_CHECK_INTERVAL = 60       # HF kontrol araligi (saniye)
HF_KEEP_LAST = 2             # HF'de tutulacak en guncel checkpoint sayisi
MAX_SESSION_MISSING = 3      # Ust uste kac `colab sessions` kontrolunde yoksa kurtar

EXPECTED_VOCAB_FP = 14006730773891962284
BACKFILL_STEPS = ["002000", "004000"]
DRIVE_DELETE_HF = True
RUN_SAMPLE_ON_SYNC = True
SAMPLE_DEVICE = "cuda"
SAMPLE_PROMPT = "Türkiye'nin başkenti"

BENCH_RUNS_DIR = Path(REPO_PATH) / "runs" / "bench_vllm_v2"
BENCH_WORK_DIR = Path(REPO_PATH) / "checkpoints" / "bench_vllm_v2"
BENCH_RESULTS_LOG = Path(LOCAL_DIR) / "benchmark_results.jsonl"
BENCH_VLLM_PYTHON = "/home/agnes/venvs/vllm/bin/python"
BENCH_CHECK_INTERVAL = 60
BENCH_REPEAT = 2
BENCH_BOOTSTRAP = 2000
BENCH_MIN_STEP = 18_000

CU_FALLBACK_INITIAL = 304.55
CU_FALLBACK_PER_HOUR = 13.10

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def load_hf_token() -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    if os.path.exists(HF_TOKEN_FILE):
        try:
            with open(HF_TOKEN_FILE, "r", encoding="utf-8") as f:
                return f.read().strip()
        except Exception:
            return ""
    return ""


def load_json_file(path: str, default: dict) -> dict:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                merged = dict(default)
                merged.update(data)
                return merged
        except Exception:
            pass
    return dict(default)


def save_json_atomic(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


HF_TOKEN = load_hf_token()
os.makedirs(LOCAL_DIR, exist_ok=True)
api = HfApi(token=HF_TOKEN) if HF_TOKEN else None

SAVED = load_json_file(STATE_FILE, {})
PIPELINE_DEFAULT = {
    "synced": [],
    "sha256": {},
    "drive_count": 0,
    "hf_deleted": 0,
    "pending_backfill": [f"300m_max-step{s}.pt" for s in BACKFILL_STEPS],
    "last_ckpt": "-",
    "last_sha": "-",
    "last_test": "-",
    "last_status": "BEKLIYOR",
}
PIPELINE_STATE = load_json_file(PIPELINE_STATE_FILE, PIPELINE_DEFAULT)

EVENTS: deque[tuple[str, str, str]] = deque(maxlen=10)
for raw_ev in SAVED.get("events", [])[-6:]:
    if isinstance(raw_ev, dict) and {"ts", "level", "msg"} <= raw_ev.keys():
        EVENTS.append((str(raw_ev["ts"]), str(raw_ev["level"]), str(raw_ev["msg"])))
    elif isinstance(raw_ev, str):
        clean = strip_ansi(raw_ev).strip()
        m = re.match(r"^(\d\d:\d\d:\d\d)\s+\[([A-Z]+)\s*\]\s+(.*)$", clean)
        if m:
            EVENTS.append((m.group(1), m.group(2), m.group(3)))
        elif clean:
            EVENTS.append(("--:--:--", "INFO", clean))

START_TIME = time.time()
PREV_ELAPSED_S = float(SAVED.get("elapsed_total_s", 0.0))
CU_BALANCE = float(SAVED.get("cu_balance", CU_FALLBACK_INITIAL))
CU_PER_HOUR = float(SAVED.get("cu_per_hour", CU_FALLBACK_PER_HOUR))
CU_SOURCE = str(SAVED.get("cu_source", "kayit"))
CU_LAST_CHECK = 0.0
LAST_CU_TICK = time.time()

UI_LOCK = threading.Lock()
PIPELINE_LOCK = threading.Lock()
HF_SYNC_LOCK = threading.Lock()
BENCH_LOCK = threading.Lock()

BENCH_STATE: dict[str, object] = {
    "enabled": True,
    "status": "BOSTA",
    "active_ckpt": "",
    "last_error": "",
    "last_score": None,
}

LAST_HF_SYNC = 0.0
SEEN_HF_CKPTS: set[str] = set()
LATEST_HF_CKPT = "-"


def add_event(level: str, msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    with UI_LOCK:
        EVENTS.append((ts, level.upper(), msg))


def set_pipeline_status(
    status: str,
    ckpt: str | None = None,
    sha: str | None = None,
    test: str | None = None,
) -> None:
    with PIPELINE_LOCK:
        PIPELINE_STATE["last_status"] = status
        if ckpt is not None:
            PIPELINE_STATE["last_ckpt"] = ckpt
        if sha is not None:
            PIPELINE_STATE["last_sha"] = sha
        if test is not None:
            PIPELINE_STATE["last_test"] = test
        save_json_atomic(PIPELINE_STATE_FILE, PIPELINE_STATE)


def get_pipeline_snapshot() -> dict:
    with PIPELINE_LOCK:
        return {
            "last_status": PIPELINE_STATE.get("last_status", "BEKLIYOR"),
            "last_ckpt": PIPELINE_STATE.get("last_ckpt", "-"),
            "last_sha": PIPELINE_STATE.get("last_sha", "-"),
            "last_test": PIPELINE_STATE.get("last_test", "-"),
            "drive_count": int(PIPELINE_STATE.get("drive_count", 0)),
            "hf_deleted": int(PIPELINE_STATE.get("hf_deleted", 0)),
            "pending_backfill": list(PIPELINE_STATE.get("pending_backfill", [])),
        }


def latest_synced_step() -> int:
    best = 0
    with PIPELINE_LOCK:
        synced = PIPELINE_STATE.get("synced", []) or []
    for f in synced:
        m = re.search(r"step(\d+)", f)
        if m:
            best = max(best, int(m.group(1)))
    return best


def save_state(last_vm_state: dict) -> None:
    try:
        with UI_LOCK:
            ev_list = [f"{ts} [{lvl:<4}] {msg}" for ts, lvl, msg in EVENTS]
        payload = {
            "cu_balance": round(CU_BALANCE, 4),
            "cu_per_hour": round(CU_PER_HOUR, 4),
            "cu_source": CU_SOURCE,
            "elapsed_total_s": round(PREV_ELAPSED_S + (time.time() - START_TIME), 1),
            "last_update": datetime.now().isoformat(),
            "last_vm_state": last_vm_state,
            "events": ev_list,
        }
        save_json_atomic(STATE_FILE, payload)
    except Exception:
        pass


# === HF -> DRIVE ARSIVLEME (mevcut dogrulanmis akis) ===

def resolve_drive_300m_dir() -> Path | None:
    if G_DRIVE_OVERRIDE:
        return Path(G_DRIVE_OVERRIDE)
    for base in (Path("/mnt/g"), Path("G:/")):
        if not base.exists():
            continue
        try:
            dirs = [p for p in base.iterdir() if p.is_dir()]
        except Exception:
            continue
        if not dirs:
            continue
        preferred = [
            p for p in dirs
            if "drive" in p.name.lower() or "my drive" in p.name.lower()
        ]
        root = preferred[0] if preferred else dirs[0]
        return root / "Projects" / "bozkurt" / "300m" / "checkpoints"
    return None


def _drive_copy_and_verify_via_windows(local_file: Path, fname: str, expected_sha: str) -> tuple[bool, str]:
    if not os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop"):
        return False, "no_wsl_interop"
    try:
        win_src = subprocess.check_output(["wslpath", "-w", str(local_file)], text=True).strip()
        enc_cmd = (
            "cABhAHIAYQBtACgACgAgACAAIAAgAFsAcwB0AHIAaQBuAGcAXQAkAFMAcgBjAFAAYQB0AGgALAAK"
            "ACAAIAAgACAAWwBzAHQAcgBpAG4AZwBdACQARgBpAGwAZQBOAGEAbQBlACwACgAgACAAIAAgAFsA"
            "cwB0AHIAaQBuAGcAXQAkAEUAeABwAGUAYwB0AGUAZABTAGgAYQAKACkACgAkAEUAcgByAG8AcgBB"
            "AGMAdABpAG8AbgBQAHIAZQBmAGUAcgBlAG4AYwBlACAAPQAgACcAUwB0AG8AcAAnAAoACgBmAHUA"
            "bgBjAHQAaQBvAG4AIABHAGUAdAAtAFMAaABhADIANQA2AEgAZQB4ACgAWwBzAHQAcgBpAG4AZwBd"
            "ACQAUABhAHQAaAApACAAewAKACAAIAAgACAAJABzAGgAYQAgAD0AIABbAFMAeQBzAHQAZQBtAC4A"
            "UwBlAGMAdQByAGkAdAB5AC4AQwByAHkAcAB0AG8AZwByAGEAcABoAHkALgBTAEgAQQAyADUANgBd"
            "ADoAOgBDAHIAZQBhAHQAZQAoACkACgAgACAAIAAgACQAZgBzACAAIAA9ACAAWwBTAHkAcwB0AGUA"
            "bQAuAEkATwAuAEYAaQBsAGUAXQA6ADoATwBwAGUAbgBSAGUAYQBkACgAJABQAGEAdABoACkACgAg"
            "ACAAIAAgAHQAcgB5ACAAewAKACAAIAAgACAAIAAgACAAIAAkAGIAdQBmACAAPQAgAE4AZQB3AC0A"
            "TwBiAGoAZQBjAHQAIABiAHkAdABlAFsAXQAgACgAOAAgACoAIAAxADAAMgA0ACAAKgAgADEAMAAy"
            "ADQAKQAKACAAIAAgACAAIAAgACAAIAB3AGgAaQBsAGUAIAAoACgAJAByAGUAYQBkACAAPQAgACQA"
            "ZgBzAC4AUgBlAGEAZAAoACQAYgB1AGYALAAgADAALAAgACQAYgB1AGYALgBMAGUAbgBnAHQAaAAp"
            "ACkAIAAtAGcAdAAgADAAKQAgAHsACgAgACAAIAAgACAAIAAgACAAIAAgACAAIABbAHYAbwBpAGQA"
            "XQAkAHMAaABhAC4AVAByAGEAbgBzAGYAbwByAG0AQgBsAG8AYwBrACgAJABiAHUAZgAsACAAMAAs"
            "ACAAJAByAGUAYQBkACwAIAAkAGIAdQBmACwAIAAwACkACgAgACAAIAAgACAAIAAgACAAfQAKACAA"
            "IAAgACAAIAAgACAAIABbAHYAbwBpAGQAXQAkAHMAaABhAC4AVAByAGEAbgBzAGYAbwByAG0ARgBp"
            "AG4AYQBsAEIAbABvAGMAawAoAFsAYgB5AHQAZQBbAF0AXQA6ADoAbgBlAHcAKAAwACkALAAgADAA"
            "LAAgADAAKQAKACAAIAAgACAAIAAgACAAIAByAGUAdAB1AHIAbgAgACgAWwBTAHkAcwB0AGUAbQAu"
            "AEIAaQB0AEMAbwBuAHYAZQByAHQAZQByAF0AOgA6AFQAbwBTAHQAcgBpAG4AZwAoACQAcwBoAGEA"
            "LgBIAGEAcwBoACkAIAAtAHIAZQBwAGwAYQBjAGUAIAAnAC0AJwAsACAAJwAnACkALgBUAG8ATABv"
            "AHcAZQByACgAKQAKACAAIAAgACAAfQAgAGYAaQBuAGEAbABsAHkAIAB7AAoAIAAgACAAIAAgACAA"
            "IAAgACQAZgBzAC4ARABpAHMAcABvAHMAZQAoACkACgAgACAAIAAgACAAIAAgACAAJABzAGgAYQAu"
            "AEQAaQBzAHAAbwBzAGUAKAApAAoAIAAgACAAIAB9AAoAfQAKAAoAJAByAG8AbwB0ACAAPQAgAEcA"
            "ZQB0AC0AQwBoAGkAbABkAEkAdABlAG0AIAAtAEwAaQB0AGUAcgBhAGwAUABhAHQAaAAgACcARwA6"
            "AFwAJwAgAC0ARABpAHIAZQBjAHQAbwByAHkAIAAtAEUAcgByAG8AcgBBAGMAdABpAG8AbgAgAFMA"
            "aQBsAGUAbgB0AGwAeQBDAG8AbgB0AGkAbgB1AGUAIAB8AAoAIAAgACAAIABXAGgAZQByAGUALQBP"
            "AGIAagBlAGMAdAAgAHsAIAAkAF8ALgBOAGEAbQBlACAALQBtAGEAdABjAGgAIAAnAEQAcgBpAHYA"
            "ZQAnACAAfQAgAHwACgAgACAAIAAgAFMAZQBsAGUAYwB0AC0ATwBiAGoAZQBjAHQAIAAtAEYAaQBy"
            "AHMAdAAgADEAIAAtAEUAeABwAGEAbgBkAFAAcgBvAHAAZQByAHQAeQAgAEYAdQBsAGwATgBhAG0A"
            "ZQAKAGkAZgAgACgALQBuAG8AdAAgACQAcgBvAG8AdAApACAAewAgAHQAaAByAG8AdwAgACcARABS"
            "AEkAVgBFAF8ATgBPAFQAXwBGAE8AVQBOAEQAJwAgAH0ACgAKACQAZABzAHQARABpAHIAIAA9ACAA"
            "SgBvAGkAbgAtAFAAYQB0AGgAIAAkAHIAbwBvAHQAIAAnAFAAcgBvAGoAZQBjAHQAcwBcAGIAbwB6"
            "AGsAdQByAHQAXAAzADAAMABtAFwAYwBoAGUAYwBrAHAAbwBpAG4AdABzACcACgBOAGUAdwAtAEkA"
            "dABlAG0AIAAtAEkAdABlAG0AVAB5AHAAZQAgAEQAaQByAGUAYwB0AG8AcgB5ACAALQBGAG8AcgBj"
            "AGUAIAAtAFAAYQB0AGgAIAAkAGQAcwB0AEQAaQByACAAfAAgAE8AdQB0AC0ATgB1AGwAbAAKAAoA"
            "JABwAGEAcgB0ACAAPQAgAEoAbwBpAG4ALQBQAGEAdABoACAAJABkAHMAdABEAGkAcgAgACgAJABG"
            "AGkAbABlAE4AYQBtAGUAIAArACAAJwAuAHAAYQByAHQAJwApAAoAJABkAHMAdAAgACAAPQAgAEoA"
            "bwBpAG4ALQBQAGEAdABoACAAJABkAHMAdABEAGkAcgAgACQARgBpAGwAZQBOAGEAbQBlAAoACgBD"
            "AG8AcAB5AC0ASQB0AGUAbQAgAC0ATABpAHQAZQByAGEAbABQAGEAdABoACAAJABTAHIAYwBQAGEA"
            "dABoACAALQBEAGUAcwB0AGkAbgBhAHQAaQBvAG4AIAAkAHAAYQByAHQAIAAtAEYAbwByAGMAZQAK"
            "ACQAYQBjAHQAdQBhAGwAIAA9ACAARwBlAHQALQBTAGgAYQAyADUANgBIAGUAeAAgACQAcABhAHIA"
            "dAAKAGkAZgAgACgAJABhAGMAdAB1AGEAbAAgAC0AbgBlACAAJABFAHgAcABlAGMAdABlAGQAUwBo"
            "AGEALgBUAG8ATABvAHcAZQByACgAKQApACAAewAKACAAIAAgACAAUgBlAG0AbwB2AGUALQBJAHQA"
            "ZQBtACAALQBMAGkAdABlAHIAYQBsAFAAYQB0AGgAIAAkAHAAYQByAHQAIAAtAEYAbwByAGMAZQAg"
            "AC0ARQByAHIAbwByAEEAYwB0AGkAbwBuACAAUwBpAGwAZQBuAHQAbAB5AEMAbwBuAHQAaQBuAHUA"
            "ZQAKACAAIAAgACAAdABoAHIAbwB3ACAAJwBTAEgAQQBfAE0ASQBTAE0AQQBUAEMASAAnAAoAfQAK"
            "AE0AbwB2AGUALQBJAHQAZQBtACAALQBMAGkAdABlAHIAYQBsAFAAYQB0AGgAIAAkAHAAYQByAHQA"
            "IAAtAEQAZQBzAHQAaQBuAGEAdABpAG8AbgAgACQAZABzAHQAIAAtAEYAbwByAGMAZQAKAFcAcgBp"
            "AHQAZQAtAE8AdQB0AHAAdQB0ACAAJABhAGMAdAB1AGEAbAA="
        )
        runner = (
            "$sb = [ScriptBlock]::Create([System.Text.Encoding]::Unicode.GetString([System.Convert]::FromBase64String('"
            + enc_cmd
            + "'))); "
            "& $sb -SrcPath '" + win_src.replace("'", "''") + "' "
            "-FileName '" + fname.replace("'", "''") + "' "
            "-ExpectedSha '" + expected_sha.lower() + "'"
        )
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", runner],
            capture_output=True, text=True, timeout=900,
        )
        if res.returncode != 0:
            lines = [ln.strip() for ln in (res.stderr or res.stdout or "").splitlines() if ln.strip()]
            return False, (lines[-1][:70] if lines else f"ps_rc={res.returncode}")
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        out_hash = lines[-1].lower() if lines else ""
        return (out_hash == expected_sha.lower()), out_hash or "empty_hash"
    except Exception as e:
        return False, str(e)[:70]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_venv_python() -> Path | None:
    for rel in (".venv/bin/python", ".venv/Scripts/python.exe"):
        p = Path(REPO_PATH) / rel
        if p.exists():
            return p
    return None


def cleanup_incomplete_hf_cache(fname: str) -> None:
    cache_root = Path(LOCAL_DIR) / ".cache" / "huggingface"
    if not cache_root.exists():
        return
    for p in cache_root.rglob("*"):
        if p.is_file() and (p.name.endswith(".incomplete") or p.name.endswith(".lock")) and fname in str(p):
            try:
                p.unlink()
            except Exception:
                pass


def _verify_via_win_python(ckpt_path: Path, win_py: Path) -> tuple[bool, str]:
    try:
        win_ckpt = subprocess.check_output(["wslpath", "-w", str(ckpt_path)], text=True).strip()
        cmd = [
            str(win_py), "-c",
            f"import torch; ck=torch.load(r'{win_ckpt}', map_location='cpu', weights_only=False); "
            f"print(ck.get('step'), ck.get('vocab_fingerprint'))",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            return False, f"win_torch:{(res.stderr or res.stdout).strip()[:35]}"
        parts = res.stdout.strip().splitlines()[-1].split()
        step = parts[0] if parts else "?"
        fp = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
        if fp != EXPECTED_VOCAB_FP:
            return False, f"fp_hata({fp})"
        return True, f"OK(step={step})"
    except Exception as e:
        return False, f"win_exc:{str(e)[:30]}"


def verify_checkpoint(ckpt_path: Path) -> tuple[bool, str]:
    try:
        import torch
        meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        fp = meta.get("vocab_fingerprint")
        if fp != EXPECTED_VOCAB_FP:
            return False, f"fp_hata({fp})"
        step = meta.get("step", "?")
        ok, info = True, f"OK(step={step})"
    except ModuleNotFoundError:
        win_py = Path(REPO_PATH) / ".venv" / "Scripts" / "python.exe"
        if win_py.exists() and os.path.exists("/proc/sys/fs/binfmt_misc/WSLInterop"):
            ok, info = _verify_via_win_python(ckpt_path, win_py)
            if not ok:
                return False, info
        else:
            return False, "load_hata:torch_yok"
    except Exception as e:
        return False, f"load_hata:{str(e)[:30]}"

    vocab = Path(REPO_PATH) / VOCAB_REL
    venv_py = resolve_venv_python()
    if RUN_SAMPLE_ON_SYNC and vocab.exists() and venv_py is not None and venv_py.suffix != ".exe":
        env = dict(os.environ, PYTHONPATH=str(Path(REPO_PATH) / "src"))
        try:
            res = subprocess.run(
                [
                    str(venv_py), "-m", "bozkurt.sample", str(ckpt_path), SAMPLE_PROMPT,
                    "--vocab", str(vocab), "--max-new-tokens", "32", "--temperature", "0.7",
                    "--top-k", "40", "--seed", "42", "--device", SAMPLE_DEVICE,
                ],
                env=env, capture_output=True, text=True, timeout=180,
            )
            if res.returncode != 0:
                err_tail = (res.stderr or res.stdout or "").strip().splitlines()
                last_err = err_tail[-1][:45] if err_tail else f"rc={res.returncode}"
                add_event("WARN", f"sample uyarisi ({ckpt_path.name}): {last_err}")
                return False, f"sample_hata({info})"
        except Exception as e:
            return False, f"sample_exc:{str(e)[:30]}"
    return ok, info


def find_local_checkpoint(fname: str) -> Path | None:
    for p in (
        Path(LOCAL_DIR) / "checkpoints" / fname,
        Path(LOCAL_DIR) / fname,
        Path("/tmp/bozkurt_chk") / "checkpoints" / fname,
        Path("/tmp/bozkurt_chk") / fname,
    ):
        if p.exists() and p.is_file() and p.stat().st_size > 1024 * 1024:
            return p
    return None


def list_hf_checkpoints() -> list[str]:
    assert api is not None
    files = api.list_repo_files(repo_id=HF_REPO_ID, repo_type="dataset", revision=HF_BRANCH)
    return sorted(
        [f for f in files if f.startswith("checkpoints/") and f.endswith(".pt")],
        key=lambda x: int(m.group(1)) if (m := re.search(r"step(\d+)", x)) else -1,
    )


def process_single_checkpoint(
    fname: str,
    remote_path: str | None,
    drive_dir: Path | None,
    allow_delete_hf: bool,
) -> bool:
    if not api or not HF_TOKEN:
        return False
    local_file = find_local_checkpoint(fname)
    downloaded_now = False

    if local_file is None:
        if not remote_path:
            return False
        set_pipeline_status("INDIRILIYOR", ckpt=fname)
        add_event("INFO", f"HF indiriliyor: {fname}")
        try:
            local_file = Path(
                hf_hub_download(
                    repo_id=HF_REPO_ID,
                    filename=remote_path,
                    repo_type="dataset",
                    revision=HF_BRANCH,
                    local_dir=LOCAL_DIR,
                    token=HF_TOKEN,
                )
            )
            downloaded_now = True
        except Exception as e:
            cleanup_incomplete_hf_cache(fname)
            set_pipeline_status("DL_HATA", ckpt=fname, test=str(e)[:30])
            add_event("ERR", f"Indirme hatasi ({fname}): {str(e)[:50]}")
            return False

    set_pipeline_status("TEST", ckpt=fname)
    ok, test_info = verify_checkpoint(local_file)
    if not ok:
        if downloaded_now:
            try:
                local_file.unlink(missing_ok=True)
            except Exception:
                pass
        set_pipeline_status("TEST_HATA", ckpt=fname, test=test_info)
        add_event("ERR", f"Test gecmedi ({fname}): {test_info}")
        return False

    src_sha = sha256_file(local_file)
    sha_short = src_sha[:10]
    set_pipeline_status("DRIVE_YAZ", ckpt=fname, sha=sha_short, test=test_info)
    drive_ok = False

    if drive_dir is not None:
        try:
            drive_dir.mkdir(parents=True, exist_ok=True)
            dst = drive_dir / fname
            tmp = drive_dir / f"{fname}.part.{os.getpid()}"
            already_verified = (
                dst.exists()
                and dst.stat().st_size == local_file.stat().st_size
                and sha256_file(dst) == src_sha
            )
            if not already_verified:
                shutil.copy2(local_file, tmp)
                dst_sha = sha256_file(tmp)
                if tmp.stat().st_size != local_file.stat().st_size or dst_sha != src_sha:
                    tmp.unlink(missing_ok=True)
                    set_pipeline_status("SHA_HATA", ckpt=fname, sha=sha_short, test=test_info)
                    add_event("ERR", f"SHA256 uyusmadi: {fname}")
                    return False
                tmp.replace(dst)
                add_event("OK", f"Drive+SHA OK: {fname} ({src_sha[:8]})")
            drive_ok = True
        except Exception as e:
            add_event("WARN", f"WSL Drive yazma basarisiz: {str(e)[:35]}")

    if not drive_ok:
        ok_win, win_info = _drive_copy_and_verify_via_windows(local_file, fname, src_sha)
        if not ok_win:
            set_pipeline_status("DRIVE_YOK", ckpt=fname, sha=sha_short, test=test_info)
            add_event("WARN", f"Drive yolu yok ({win_info}), HF silinmedi: {fname}")
            return False
        add_event("OK", f"WinDrive+SHA OK: {fname} ({src_sha[:8]})")

    with PIPELINE_LOCK:
        if fname not in PIPELINE_STATE["synced"]:
            PIPELINE_STATE["synced"].append(fname)
            PIPELINE_STATE["drive_count"] = int(PIPELINE_STATE.get("drive_count", 0)) + 1
        PIPELINE_STATE["sha256"][fname] = src_sha
        pending = PIPELINE_STATE.get("pending_backfill", [])
        if fname in pending:
            pending.remove(fname)
            PIPELINE_STATE["pending_backfill"] = pending
        save_json_atomic(PIPELINE_STATE_FILE, PIPELINE_STATE)

    deleted = False
    if DRIVE_DELETE_HF and allow_delete_hf and remote_path:
        try:
            current_pts = list_hf_checkpoints()
            if remote_path in current_pts and len(current_pts) > 1:
                api.delete_file(
                    path_in_repo=remote_path,
                    repo_id=HF_REPO_ID,
                    repo_type="dataset",
                    revision=HF_BRANCH,
                    commit_message=f"move {fname} to drive 300m",
                )
                deleted = True
                with PIPELINE_LOCK:
                    PIPELINE_STATE["hf_deleted"] = int(PIPELINE_STATE.get("hf_deleted", 0)) + 1
                    save_json_atomic(PIPELINE_STATE_FILE, PIPELINE_STATE)
                add_event("OK", f"HF temizlendi: {fname}")
        except Exception as e:
            add_event("WARN", f"HF silme atlandi ({fname}): {str(e)[:45]}")

    set_pipeline_status("SILINDI" if deleted else "TAMAM", ckpt=fname, sha=sha_short, test=test_info)
    return True


def prune_hf_orphan_lfs() -> tuple[int, int]:
    """Delete unreferenced LFS/Xet blobs after super_squash_history.

    On Xet-enabled HF dataset repos, super_squash_history rewrites git history
    without immediately purging orphaned blobs from usedStorage. Only blobs
    not referenced on HF_BRANCH and already SHA-verified in Drive state are
    deleted so in-flight uploads and unbacked files can never be touched.
    """
    if not HF_TOKEN:
        return 0, 0
    refs = api.list_repo_refs(HF_REPO_ID, repo_type="dataset", include_pull_requests=True)
    if len(refs.branches) > 1 or refs.tags or getattr(refs, "pull_requests", None) or getattr(refs, "converts", None):
        add_event("WARN", "LFS budama atlandi: ek branch/tag/PR mevcut.")
        return 0, 0
    auth_headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    tree_req = urllib.request.Request(
        f"https://huggingface.co/api/datasets/{HF_REPO_ID}/tree/{HF_BRANCH}?recursive=true",
        headers=auth_headers,
    )
    with urllib.request.urlopen(tree_req, timeout=30) as resp:
        tree = json.loads(resp.read().decode("utf-8"))
    keep_shas = {
        node["lfs"]["oid"]
        for node in tree
        if node.get("type") == "file" and isinstance(node.get("lfs"), dict) and node["lfs"].get("oid")
    }
    if not keep_shas:
        return 0, 0

    lfs_req = urllib.request.Request(
        f"https://huggingface.co/api/datasets/{HF_REPO_ID}/lfs-files?limit=1000",
        headers=auth_headers,
    )
    with urllib.request.urlopen(lfs_req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))

    with PIPELINE_LOCK:
        drive_sha = dict(PIPELINE_STATE.get("sha256", {}))

    shas: list[str] = []
    freed_bytes = 0
    for item in items:
        file_oid = item.get("fileOid", "")
        fname = os.path.basename(item.get("filename", ""))
        if not file_oid or file_oid in keep_shas:
            continue
        if drive_sha.get(fname) != file_oid:
            continue
        shas.append(file_oid)
        freed_bytes += int(item.get("size") or 0)

    if not shas:
        return 0, 0

    del_req = urllib.request.Request(
        f"https://huggingface.co/api/datasets/{HF_REPO_ID}/lfs-files/batch",
        data=json.dumps({"deletions": {"sha": shas, "rewriteHistory": False}}).encode("utf-8"),
        headers={**auth_headers, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(del_req, timeout=60) as resp:
        if resp.status >= 300:
            raise RuntimeError(f"lfs-files/batch HTTP {resp.status}")
    return len(shas), freed_bytes


def sync_hf_only() -> None:
    global LAST_HF_SYNC, LATEST_HF_CKPT
    if not api or not HF_TOKEN:
        return
    if not HF_SYNC_LOCK.acquire(blocking=False):
        return
    try:
        pt_files = list_hf_checkpoints()
        pt_map = {os.path.basename(f): f for f in pt_files}
        drive_dir = resolve_drive_300m_dir()

        if pt_files:
            LATEST_HF_CKPT = os.path.basename(pt_files[-1])
            for fpath in pt_files:
                fname = os.path.basename(fpath)
                if fname not in SEEN_HF_CKPTS:
                    SEEN_HF_CKPTS.add(fname)
                    add_event("OK", f"HF yedek dogrulandi: {fname}")

        snap = get_pipeline_snapshot()
        for fname in snap["pending_backfill"]:
            remote_p = pt_map.get(fname)
            local_ok = find_local_checkpoint(fname) is not None
            if remote_p or local_ok:
                allow_del = (remote_p is not None) and (len(pt_files) > 1)
                process_single_checkpoint(fname, remote_p, drive_dir, allow_delete_hf=allow_del)
                pt_files = list_hf_checkpoints()
                pt_map = {os.path.basename(f): f for f in pt_files}

        if pt_files:
            latest_remote = pt_files[-1]
            latest_name = os.path.basename(latest_remote)
            if latest_name not in PIPELINE_STATE.get("synced", []):
                process_single_checkpoint(latest_name, latest_remote, drive_dir, allow_delete_hf=False)

        pt_files = list_hf_checkpoints()
        squashed = False
        if len(pt_files) > HF_KEEP_LAST:
            for old_f in pt_files[:-HF_KEEP_LAST]:
                fname = os.path.basename(old_f)
                if process_single_checkpoint(fname, old_f, drive_dir, allow_delete_hf=True):
                    squashed = True
            if squashed:
                try:
                    api.super_squash_history(
                        repo_id=HF_REPO_ID,
                        repo_type="dataset",
                        branch=HF_BRANCH,
                        commit_message="squash history to free storage",
                    )
                    add_event("OK", "HF gecmisi sikistirildi.")
                except Exception as e:
                    add_event("WARN", f"Squash uyarisi: {str(e)[:45]}")
        if squashed or LAST_HF_SYNC == 0.0:
            try:
                pruned, freed_b = prune_hf_orphan_lfs()
                if pruned:
                    add_event("OK", f"HF yetim LFS temizlendi: {pruned} dosya ({freed_b / 1e9:.1f} GB)")
            except Exception as e:
                add_event("WARN", f"LFS budama uyarisi: {str(e)[:45]}")
    except Exception as e:
        add_event("ERR", f"HF hata: {str(e)[:55]}")
    finally:
        LAST_HF_SYNC = time.time()
        HF_SYNC_LOCK.release()


def hf_worker() -> None:
    sync_hf_only()
    while True:
        time.sleep(HF_CHECK_INTERVAL)
        sync_hf_only()


# === OTOMATIK BENCHMARK (bench_vllm_v2, YEREL GPU) ===

def set_bench_state(
    *,
    status: str | None = None,
    active_ckpt: str | None = None,
    last_error: str | None = None,
    enabled: bool | None = None,
    last_score: float | None = None,
) -> None:
    with BENCH_LOCK:
        if status is not None:
            BENCH_STATE["status"] = status
        if active_ckpt is not None:
            BENCH_STATE["active_ckpt"] = active_ckpt
        if last_error is not None:
            BENCH_STATE["last_error"] = last_error
        if enabled is not None:
            BENCH_STATE["enabled"] = enabled
        if last_score is not None:
            BENCH_STATE["last_score"] = last_score


def get_bench_state() -> dict[str, object]:
    with BENCH_LOCK:
        return dict(BENCH_STATE)


def _step_from_name(name: str) -> int:
    m = re.search(r"step(\d+)", name)
    return int(m.group(1)) if m else -1


def append_bench_log(record: dict) -> None:
    try:
        BENCH_RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with BENCH_RESULTS_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def load_recent_benchmarks(limit: int = 3) -> list[dict]:
    if not BENCH_RUNS_DIR.exists():
        return []
    entries: list[tuple[str, float, dict]] = []
    for bj in BENCH_RUNS_DIR.glob("*/bench.json"):
        try:
            data = json.loads(bj.read_text(encoding="utf-8"))
        except Exception:
            continue
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        total = data.get("total") if isinstance(data.get("total"), dict) else {}
        cats = data.get("categories") if isinstance(data.get("categories"), dict) else {}

        def cscore(key: str) -> float | None:
            val = cats.get(key)
            if isinstance(val, dict):
                val = val.get("score")
            return float(val) if isinstance(val, (int, float)) else None

        raw_val = total.get("raw", data.get("total_score"))
        if not isinstance(raw_val, (int, float)):
            continue
        norm_val = total.get("normalized")
        gen_at = str(meta.get("generated_at") or "")
        entries.append((
            gen_at,
            bj.stat().st_mtime,
            {
                "tag": bj.parent.name,
                "step": meta.get("step") or _step_from_name(bj.parent.name),
                "generated_at": gen_at,
                "raw": float(raw_val),
                "norm": float(norm_val) if isinstance(norm_val, (int, float)) else None,
                "lm": cscore("language_modeling"),
                "grammar": cscore("grammar"),
                "knowledge": cscore("knowledge"),
                "math": cscore("math"),
                "logic": cscore("logic"),
                "code": cscore("code"),
                "generation": cscore("generation"),
                "context": cscore("context"),
                "instruction": cscore("instruction_format"),
            },
        ))
    entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
    # Return oldest -> newest among the most recent `limit` runs for natural delta reading.
    return [item[2] for item in reversed(entries[:limit])]


def find_next_benchmark_candidate() -> Path | None:
    ckpt_dir = Path(LOCAL_DIR) / "checkpoints"
    if not ckpt_dir.exists():
        return None
    done_tags = {p.parent.name for p in BENCH_RUNS_DIR.glob("*/bench.json")} if BENCH_RUNS_DIR.exists() else set()
    max_done_300m = max(
        (_step_from_name(t) for t in done_tags if t.startswith("300m_max-step")),
        default=BENCH_MIN_STEP - 1,
    )
    with PIPELINE_LOCK:
        synced_set = set(PIPELINE_STATE.get("synced", []) or [])

    now = time.time()
    candidates: list[tuple[int, Path]] = []
    for p in ckpt_dir.glob("300m_max-step*.pt"):
        tag = p.stem
        if tag in done_tags:
            continue
        step = _step_from_name(p.name)
        if step <= max_done_300m:
            continue
        # Only benchmark completed files (synced by pipeline or stable on disk).
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_size < 1024 * 1024 * 1024:
            continue
        if p.name not in synced_set and (now - st.st_mtime) < 15:
            continue
        candidates.append((step, p))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def run_benchmark_for_checkpoint(ckpt_path: Path) -> bool:
    tag = ckpt_path.stem
    step = _step_from_name(ckpt_path.name)
    out_dir = BENCH_RUNS_DIR / tag
    vocab_path = Path(REPO_PATH) / VOCAB_REL
    if not Path(BENCH_VLLM_PYTHON).exists():
        err = f"vLLM python bulunamadi: {BENCH_VLLM_PYTHON}"
        set_bench_state(status="HATA", active_ckpt=tag, last_error=err)
        add_event("ERR", err)
        return False
    if not vocab_path.exists():
        err = f"Vocab bulunamadi: {vocab_path}"
        set_bench_state(status="HATA", active_ckpt=tag, last_error=err)
        add_event("ERR", err)
        return False

    # Enforce single-GPU rule before launching local vLLM server.
    busy = subprocess.run(["pgrep", "-f", "vllm serve .*bozkurt"], capture_output=True, text=True)
    if busy.returncode == 0:
        set_bench_state(status="GPU MESGUL", active_ckpt=tag, last_error="")
        return False

    BENCH_WORK_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    incoming = BENCH_WORK_DIR / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    st_path = incoming / f"{tag}.safetensors"
    hf_dir = BENCH_WORK_DIR / f"{tag}-hf"
    env = dict(os.environ, PYTHONPATH=str(Path(REPO_PATH) / "src"))
    serve_sh = Path(REPO_PATH) / "scripts/bench_vllm_v2/serve.sh"
    stop_sh = Path(REPO_PATH) / "scripts/bench_vllm_v2/stop.sh"
    export_py = Path(REPO_PATH) / "scripts/colab_train/export_inference.py"
    prepare_py = Path(REPO_PATH) / "scripts/bench_vllm_v2/prepare_model.py"
    run_py = Path(REPO_PATH) / "scripts/bench_vllm_v2/run_bench.py"
    summarize_py = Path(REPO_PATH) / "scripts/bench_vllm_v2/summarize_checkpoints.py"

    def _run(cmd: list[str], *, extra_env: dict | None = None, timeout: int = 600) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            env=extra_env or env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    started_serve = False
    try:
        set_bench_state(status="HAZIRLANIYOR", active_ckpt=tag, last_error="")
        add_event("INFO", f"Benchmark basladi: {tag}")

        res = _run([BENCH_VLLM_PYTHON, str(export_py), str(ckpt_path), "--out", str(st_path)], timeout=300)
        if res.returncode != 0:
            raise RuntimeError(f"export_inference: {(res.stderr or res.stdout)[-180:]}")

        res = _run([BENCH_VLLM_PYTHON, str(prepare_py), "--checkpoint", str(st_path), "--out", str(hf_dir)], timeout=300)
        if res.returncode != 0:
            raise RuntimeError(f"prepare_model: {(res.stderr or res.stdout)[-180:]}")

        set_bench_state(status="SERVE", active_ckpt=tag)
        serve_env = dict(env, MODEL_DIR=str(hf_dir))
        # Mark before launching: serve.sh may spawn vLLM and still fail its readiness check,
        # so stop.sh must always run to avoid an orphaned server that blocks the GPU.
        started_serve = True
        res = _run(["bash", str(serve_sh)], extra_env=serve_env, timeout=420)
        if res.returncode != 0:
            raise RuntimeError(f"serve.sh: {(res.stderr or res.stdout)[-180:]}")

        set_bench_state(status="KOSUYOR", active_ckpt=tag)
        res = _run(
            [
                BENCH_VLLM_PYTHON, str(run_py),
                "--checkpoint", str(ckpt_path),
                "--step", str(step),
                "--out", str(out_dir),
                "--vocab", str(vocab_path),
                "--repeat", str(BENCH_REPEAT),
                "--bootstrap", str(BENCH_BOOTSTRAP),
            ],
            timeout=1800,
        )
        if res.returncode != 0:
            raise RuntimeError(f"run_bench: {(res.stderr or res.stdout)[-180:]}")

        # Refresh summary table on best-effort basis; bench.json is already written.
        _run(
            [
                BENCH_VLLM_PYTHON, str(summarize_py),
                "--runs", str(BENCH_RUNS_DIR),
                "--out", str(BENCH_RUNS_DIR / "SUMMARY.md"),
                "--json", str(BENCH_RUNS_DIR / "SUMMARY.json"),
            ],
            timeout=120,
        )

        bj = out_dir / "bench.json"
        if not bj.exists():
            raise RuntimeError("bench.json olusmadi")
        data = json.loads(bj.read_text(encoding="utf-8"))
        total = data.get("total", {})
        raw_score = float(total.get("raw", data.get("total_score", 0.0)))
        norm_score = float(total.get("normalized", 0.0))
        append_bench_log({
            "timestamp": datetime.now().isoformat(),
            "checkpoint": ckpt_path.name,
            "step": step,
            "status": "ok",
            "raw": raw_score,
            "normalized": norm_score,
            "out": str(bj),
        })
        set_bench_state(status="BOSTA", active_ckpt="", last_error="", last_score=raw_score)
        add_event("OK", f"Benchmark tamam: {tag} -> {raw_score:.2f} (norm {norm_score:.4f})")
        return True
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"[:140]
        append_bench_log({
            "timestamp": datetime.now().isoformat(),
            "checkpoint": ckpt_path.name,
            "step": step,
            "status": "error",
            "error": msg,
        })
        set_bench_state(status="HATA", active_ckpt=tag, last_error=msg)
        add_event("ERR", f"Benchmark hata ({tag}): {msg[:70]}")
        return False
    finally:
        if started_serve:
            try:
                _run(["bash", str(stop_sh)], timeout=90)
            except Exception:
                pass
        try:
            st_path.unlink(missing_ok=True)
        except Exception:
            pass
        if hf_dir.exists():
            shutil.rmtree(hf_dir, ignore_errors=True)


def bench_worker() -> None:
    while True:
        cand = find_next_benchmark_candidate()
        if cand is not None:
            run_benchmark_for_checkpoint(cand)
            time.sleep(10)
        else:
            time.sleep(BENCH_CHECK_INTERVAL)


# === SSH TABANLI IZLEME (JUPYTER KERNEL'INDEN BAGIMSIZ) ===

SSH_PROBE_SOURCE = f"""
import json, math, os, pathlib, shutil, subprocess

data = {{
    "gpu_util": None,
    "vram_used": 0,
    "vram_total": 81920,
    "gpu_temp": None,
    "gpu_power": "",
    "cpu_pct": None,
    "ram_used": 0.0,
    "ram_total": 0.0,
    "disk_used": 0.0,
    "disk_total": 0.0,
    "proc": "",
    "uploader": "",
    "metrics": [],
    "val_points": [],
    "train_curve": [],
    "min_loss": None,
    "avg_last20": None,
    "avg_last100": None,
    "bad_losses": 0,
    "mirror_files": [],
    "uploader_tail": "",
}}

try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
         "--format=csv,noheader,nounits"],
        text=True, timeout=8,
    ).strip().splitlines()[0].split(",")
    data["gpu_util"] = int(out[0].strip())
    data["vram_used"] = int(out[1].strip())
    data["vram_total"] = int(out[2].strip())
    data["gpu_temp"] = int(out[3].strip())
    data["gpu_power"] = out[4].strip() + " W" if len(out) > 4 else ""
except Exception:
    pass

try:
    mem = {{}}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            k, v = line.split(":", 1)
            mem[k.strip()] = int(v.strip().split()[0])
    total_kb = mem.get("MemTotal", 0)
    avail_kb = mem.get("MemAvailable", 0)
    data["ram_total"] = round(total_kb / (1024 * 1024), 1)
    data["ram_used"] = round((total_kb - avail_kb) / (1024 * 1024), 1)
except Exception:
    pass

try:
    du = shutil.disk_usage("/content")
    data["disk_total"] = round(du.total / (1024 ** 3), 1)
    data["disk_used"] = round(du.used / (1024 ** 3), 1)
except Exception:
    pass

try:
    load1 = os.getloadavg()[0]
    ncpu = os.cpu_count() or 1
    data["cpu_pct"] = min(100, round(load1 / ncpu * 100))
except Exception:
    pass

try:
    data["proc"] = subprocess.getoutput("pgrep -af bozkurt.train | grep -v pgrep | head -n 1").strip()
    data["uploader"] = subprocess.getoutput("pgrep -af hf_uploader.py | grep -v pgrep | head -n 1").strip()
except Exception:
    pass

mp = pathlib.Path({METRICS_REMOTE_PATH!r})
if mp.exists():
    train_pts = []
    val_pts = []
    bad = 0
    for line in mp.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        ev = d.get("event")
        if ev == "train":
            loss = d.get("loss")
            if isinstance(loss, (int, float)) and math.isfinite(loss):
                train_pts.append({{
                    "step": int(d.get("step", 0)),
                    "loss": float(loss),
                    "lr": float(d.get("learning_rate", 0.0)),
                    "tps": float(d.get("tokens_per_second", 0.0)),
                    "vram": float(d.get("peak_vram_gib", 0.0)),
                    "tok": int(d.get("tokens_processed", 0)),
                    "gnorm": float(d.get("gradient_norm_pre_clip", 0.0)),
                    "wait": float(d.get("data_wait_fraction", 0.0)),
                }})
            else:
                bad += 1
        elif "validation_loss" in d:
            vl = d.get("validation_loss")
            if isinstance(vl, (int, float)) and math.isfinite(vl):
                val_pts.append({{
                    "step": int(d.get("step", 0)),
                    "loss": float(vl),
                    "ppl": float(d.get("validation_perplexity", 0.0)),
                }})
    data["bad_losses"] = bad
    data["metrics"] = train_pts[-8:]
    data["val_points"] = val_pts[-60:]
    if train_pts:
        mr = min(train_pts, key=lambda x: x["loss"])
        data["min_loss"] = {{"step": mr["step"], "loss": round(mr["loss"], 4)}}
        last20 = train_pts[-20:]
        last100 = train_pts[-100:]
        data["avg_last20"] = round(sum(x["loss"] for x in last20) / len(last20), 4)
        data["avg_last100"] = round(sum(x["loss"] for x in last100) / len(last100), 4)
        # Bucket full history into at most 96 averaged points so the chart stays crisp.
        max_pts = 96
        if len(train_pts) <= max_pts:
            data["train_curve"] = [[p["step"], round(p["loss"], 4)] for p in train_pts]
        else:
            stride = len(train_pts) / max_pts
            curve = []
            for i in range(max_pts):
                a = int(i * stride)
                b = int((i + 1) * stride) if i < max_pts - 1 else len(train_pts)
                chunk = train_pts[a:max(a + 1, b)]
                curve.append([
                    chunk[-1]["step"],
                    round(sum(x["loss"] for x in chunk) / len(chunk), 4),
                ])
            data["train_curve"] = curve

md = pathlib.Path({MIRROR_REMOTE_DIR!r})
if md.exists():
    names = {{p.name for p in md.iterdir() if p.is_file()}}
    pts = sorted(n for n in names if n.endswith(".pt"))
    data["mirror_files"] = [
        {{"name": n, "ok": f"{{n}}.sha256" in names}}
        for n in pts
    ]

up = pathlib.Path({UPLOADER_LOG_REMOTE_PATH!r})
if up.exists():
    try:
        raw = up.read_text(encoding="utf-8", errors="ignore").splitlines()
        meaningful = [ln.strip() for ln in raw if "[uploader]" in ln]
        data["uploader_tail"] = meaningful[-1][:80] if meaningful else ""
    except Exception:
        pass

print("BOZKURT_JSON:" + json.dumps(data), flush=True)
"""

SSH_PROBE_B64 = base64.b64encode(SSH_PROBE_SOURCE.encode("utf-8")).decode("ascii")


def fetch_vm_snapshot(force_ssh: bool = False) -> tuple[dict | None, str]:
    cmd = ["colab", "ssh", "-s", SESSION]
    if force_ssh:
        cmd.append("--force")
    cmd.extend([
        "--", "python3", "-c",
        f"import base64;exec(base64.b64decode('{SSH_PROBE_B64}'))",
    ])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=SSH_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f"ssh timeout ({SSH_TIMEOUT}s)"
    except Exception as e:
        return None, f"ssh hata: {str(e)[:50]}"

    out = (res.stdout or "") + "\n" + (res.stderr or "")
    for line in out.splitlines():
        if line.startswith("BOZKURT_JSON:"):
            try:
                return json.loads(line[len("BOZKURT_JSON:"):]), ""
            except json.JSONDecodeError as exc:
                return None, f"json hata: {exc}"

    if ("429" in out or "already" in out.lower()) and not force_ssh:
        add_event("WARN", "SSH 429/mesgul; --force ile yeniden deneniyor")
        return fetch_vm_snapshot(force_ssh=True)

    tail = [ln.strip() for ln in out.splitlines() if ln.strip()]
    return None, (tail[-1][:65] if tail else f"rc={res.returncode}")


def check_session_present() -> bool | None:
    """True: oturum aktif, False: oturum kesin yok, None: sorgu basarisiz."""
    try:
        res = subprocess.run(["colab", "sessions"], capture_output=True, text=True, timeout=15)
    except Exception:
        return None
    if res.returncode != 0:
        return None
    return f"[{SESSION}]" in (res.stdout or "")


def refresh_cu_usage(force: bool = False) -> None:
    global CU_BALANCE, CU_PER_HOUR, CU_SOURCE, CU_LAST_CHECK, LAST_CU_TICK
    now = time.time()
    if not force and (now - CU_LAST_CHECK) < USAGE_CHECK_INTERVAL:
        # Interpolate smoothly between live API polls.
        dt_h = max(0.0, (now - LAST_CU_TICK) / 3600.0)
        CU_BALANCE = max(0.0, CU_BALANCE - dt_h * CU_PER_HOUR)
        LAST_CU_TICK = now
        return

    CU_LAST_CHECK = now
    LAST_CU_TICK = now
    try:
        res = subprocess.run(["colab", "usage"], capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            CU_SOURCE = "tahmin"
            return
        text = res.stdout or ""
        m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", text)
        m_rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", text)
        if m_bal:
            CU_BALANCE = float(m_bal.group(1))
        if m_rate:
            CU_PER_HOUR = float(m_rate.group(1))
        if m_bal:
            CU_SOURCE = "colab usage"
    except Exception:
        CU_SOURCE = "tahmin"


def try_recover_a100() -> None:
    add_event("WARN", "Oturum kesin dustu; A100 kurtarma baslatildi...")
    ensure_sh = os.path.join(REPO_PATH, "scripts", "colab_train", "ensure_a100.sh")
    if os.path.exists(ensure_sh):
        subprocess.run(["bash", ensure_sh], env=dict(os.environ, SESSION=SESSION), check=False)
    if os.path.exists(VM_LAUNCHER) and HF_TOKEN:
        try:
            res = subprocess.run(
                ["colab", "exec", "-s", SESSION, "--timeout", "2400",
                 "--env", f"HF_TOKEN={HF_TOKEN}", "-f", VM_LAUNCHER],
                capture_output=True, text=True, timeout=2420,
            )
            if res.returncode == 0:
                add_event("OK", "VM ve egitim kurtarildi.")
            else:
                msg = (res.stderr or res.stdout or "bilinmeyen").strip().splitlines()[-1][:55]
                add_event("ERR", f"Kurtarma hatasi (rc={res.returncode}): {msg}")
        except Exception as e:
            add_event("ERR", f"Kurtarma istisnasi: {str(e)[:55]}")


# === GRAFIK VE RICH GORUNUM ===

def fmt_duration(seconds: float) -> str:
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def make_bar(pct: float, width: int = 20, color: str = "cyan") -> Text:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(width * pct / 100.0))
    t = Text()
    t.append("━" * filled, style=f"bold {color}")
    t.append("─" * (width - filled), style="grey50")
    t.append(f" {pct:5.1f}%", style="bold white")
    return t


def _draw_braille_line(
    canvas: list[list[int]],
    color_grid: list[list[int]],
    layer_bit: int,
    px0: int,
    py0: int,
    px1: int,
    py1: int,
) -> None:
    dx = abs(px1 - px0)
    dy = abs(py1 - py0)
    sx = 1 if px0 < px1 else -1
    sy = 1 if py0 < py1 else -1
    err = dx - dy
    x, y = px0, py0
    dot_bits = (
        (0x01, 0x08),
        (0x02, 0x10),
        (0x04, 0x20),
        (0x40, 0x80),
    )
    h_px = len(canvas) * 4
    w_px = len(canvas[0]) * 2
    while True:
        if 0 <= x < w_px and 0 <= y < h_px:
            cy, cx = y // 4, x // 2
            canvas[cy][cx] |= dot_bits[y % 4][x % 2]
            color_grid[cy][cx] |= layer_bit
        if x == px1 and y == py1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


def render_loss_chart(
    train_curve: list[list[float]],
    val_points: list[dict],
    width: int = 52,
    height: int = 10,
    title_prefix: str = "",
    min_step_filter: float | None = None,
) -> Text:
    if not train_curve and not val_points:
        return Text("Henuz loss verisi yok...", style="dim")

    train_xy = [(float(p[0]), float(p[1])) for p in train_curve if len(p) >= 2]
    val_xy = [(float(v["step"]), float(v["loss"])) for v in val_points if "step" in v and "loss" in v]
    if min_step_filter is not None:
        tf = [p for p in train_xy if p[0] >= min_step_filter]
        vf = [p for p in val_xy if p[0] >= min_step_filter]
        if len(tf) >= 2:
            train_xy = tf
        if vf:
            val_xy = vf

    all_steps = [x for x, _ in train_xy] + [x for x, _ in val_xy]
    min_x, max_x = min(all_steps), max(all_steps)
    if max_x <= min_x:
        max_x = min_x + 1.0

    all_ys = sorted(y for _, y in train_xy + val_xy)
    if min_step_filter is None:
        p95 = all_ys[min(len(all_ys) - 1, int(len(all_ys) * 0.95))]
        post_ys = [y for _, y in train_xy[max(0, len(train_xy) // 10):]] + [y for _, y in val_xy]
        ref_max = max(post_ys) if post_ys else p95
        y_max = min(all_ys[-1], max(p95, ref_max) * 1.04)
        y_min = max(0.0, all_ys[0] * 0.98)
        clipped = all_ys[-1] > y_max + 0.05
    else:
        span = max(0.05, all_ys[-1] - all_ys[0])
        y_max = all_ys[-1] + span * 0.08
        y_min = max(0.0, all_ys[0] - span * 0.08)
        clipped = False
    if y_max <= y_min:
        y_max = y_min + 0.2

    plot_w = max(20, width - 9)
    plot_h = max(3, height)
    w_px = plot_w * 2
    h_px = plot_h * 4

    canvas = [[0] * plot_w for _ in range(plot_h)]
    colors = [[0] * plot_w for _ in range(plot_h)]

    def to_px(x: float, y: float) -> tuple[int, int]:
        yc = max(y_min, min(y_max, y))
        px = int(round((x - min_x) / (max_x - min_x) * (w_px - 1)))
        py = int(round((y_max - yc) / (y_max - y_min) * (h_px - 1)))
        return px, py

    for i in range(len(train_xy) - 1):
        x0, y0 = to_px(*train_xy[i])
        x1, y1 = to_px(*train_xy[i + 1])
        _draw_braille_line(canvas, colors, 1, x0, y0, x1, y1)
    if len(train_xy) == 1:
        x0, y0 = to_px(*train_xy[0])
        _draw_braille_line(canvas, colors, 1, x0, y0, x0, y0)

    for i in range(len(val_xy) - 1):
        x0, y0 = to_px(*val_xy[i])
        x1, y1 = to_px(*val_xy[i + 1])
        _draw_braille_line(canvas, colors, 2, x0, y0, x1, y1)
    if len(val_xy) == 1:
        x0, y0 = to_px(*val_xy[0])
        _draw_braille_line(canvas, colors, 2, x0, y0, x0, y0)

    out = Text()
    out.append(f"  {title_prefix}", style="bold white")
    if title_prefix:
        out.append("  ")
    out.append("━━ Train", style="bold cyan")
    if val_xy:
        out.append("  ━━ Val", style="bold bright_green")
    if clipped:
        out.append(f"  (>{y_max:.1f} kirpildi)", style="dim yellow")
    out.append("\n")

    for r in range(plot_h):
        frac = r / max(1, plot_h - 1)
        y_lbl = y_max - frac * (y_max - y_min)
        is_tick = r == 0 or r == plot_h - 1 or r == plot_h // 2
        if is_tick:
            out.append(f"{y_lbl:6.2f} ", style="grey74")
        else:
            out.append("       ")
        out.append("┤" if is_tick else "│", style="grey50")
        for c in range(plot_w):
            bits = canvas[r][c]
            if bits == 0:
                if r == plot_h // 2:
                    out.append("·", style="grey35")
                else:
                    out.append(" ")
            else:
                ch = chr(0x2800 + bits)
                mask = colors[r][c]
                out.append(ch, style="bold bright_green" if (mask & 2) else "cyan")
        out.append("\n")

    out.append("       └" + "─" * plot_w + "\n", style="grey50")
    s0 = f"{int(min_x):,}"
    sm = f"{int((min_x + max_x) / 2):,}"
    s1 = f"{int(max_x):,}"
    pad_l = max(1, plot_w // 2 - len(s0) - len(sm) // 2)
    pad_r = max(1, plot_w - len(s0) - pad_l - len(sm) - len(s1))
    out.append(f"        {s0}{' ' * pad_l}{sm}{' ' * pad_r}{s1}", style="grey74")
    return out


def build_dashboard(
    state: dict,
    status_label: str,
    status_style: str,
    ssh_fails: int,
    missing_checks: int,
    console_width: int,
    console_height: int = 42,
) -> Group:
    now = datetime.now()
    total_uptime = PREV_ELAPSED_S + (time.time() - START_TIME)
    pipe = get_pipeline_snapshot()

    metrics = state.get("metrics") or []
    val_points = state.get("val_points") or []
    train_curve = state.get("train_curve") or []
    proc = state.get("proc") or ""
    pid_txt = proc.split()[0] if proc else "YOK"
    up_ok = bool(state.get("uploader"))

    # Dynamic vertical budget so everything fits in a single non-scrolling screen.
    ev_max_lines = 3 if console_height >= 46 else (2 if console_height >= 39 else 1)
    fixed_rows = 1 + 9 + 5 + 7 + 6 + (ev_max_lines + 2)
    chart_h = max(3, min(14, console_height - fixed_rows))

    # Single-line compact header (saves 2 vertical rows while staying sharp)
    hdr = Table.grid(expand=True)
    hdr.add_column(justify="left")
    hdr.add_column(justify="right")
    left_hdr = Text()
    left_hdr.append(" BOZKURT 300M SUPERVISOR ", style="bold black on cyan")
    left_hdr.append(f"  {SESSION}", style="bold cyan")
    left_hdr.append("  │  ", style="grey50")
    left_hdr.append("SSH (kernel-bagimsiz)", style="bright_green")
    right_hdr = Text()
    right_hdr.append(f"● {status_label}", style=f"bold {status_style}")
    right_hdr.append(f"  │  sure {fmt_duration(total_uptime)}  │  {now.strftime('%H:%M:%S')} ", style="grey74")
    hdr.add_row(left_hdr, right_hdr)

    # Top row: training progress + hardware & CU (exactly 7 content lines each -> 9 rows with borders)
    top_grid = Table.grid(expand=True, padding=(0, 1))
    top_grid.add_column(ratio=1)
    top_grid.add_column(ratio=1)

    train_tbl = Table.grid(padding=(0, 1))
    train_tbl.add_column(style="grey74", width=12, no_wrap=True)
    train_tbl.add_column(no_wrap=True)

    if metrics:
        last = metrics[-1]
        step = int(last["step"])
        tps = float(last.get("tps", 0.0))
        tok_total = int(last.get("tok", 0))
        rem_steps = max(0, TOTAL_STEPS - step)
        eta_s = (rem_steps * TOKENS_PER_STEP / tps) if tps > 0 else 0.0
        step_pct = step / TOTAL_STEPS * 100.0

        train_tbl.add_row("Ilerleme", make_bar(step_pct, 22, "cyan"))
        train_tbl.add_row("Adim/Token", f"[bold]{step:,}[/] / {TOTAL_STEPS:,}  [dim]({tok_total/1e9:.3f}B)[/]")
        loss_str = f"[bold cyan]{last['loss']:.4f}[/]"
        if state.get("avg_last20") is not None:
            loss_str += f"  [dim](son20: {state['avg_last20']:.4f})[/]"
        train_tbl.add_row("Train loss", loss_str)
        if val_points:
            vlast = val_points[-1]
            dv_txt = ""
            if len(val_points) >= 2:
                dv = vlast["loss"] - val_points[-2]["loss"]
                dv_txt = f" [dim]({dv:+.4f})[/]"
            train_tbl.add_row("Val loss", f"[bold bright_green]{vlast['loss']:.4f}[/]  ppl {vlast['ppl']:.2f}{dv_txt}")
        else:
            train_tbl.add_row("Val loss", "[dim]-[/]")
        min_info = state.get("min_loss")
        if isinstance(min_info, dict):
            train_tbl.add_row("En dusuk", f"{min_info['loss']:.4f} [dim](@{min_info['step']:,})[/]  │  NaN:{state.get('bad_losses', 0)}")
        else:
            train_tbl.add_row("En dusuk", "[dim]-[/]")
        train_tbl.add_row("LR / Grad", f"{last.get('lr', 0):.2e}  │  gnorm {last.get('gnorm', 0):.3f}")
        train_tbl.add_row("Hiz / ETA", f"{tps:,.0f} tok/s  │  w:{last.get('wait', 0)*100:.2f}%  │  {fmt_duration(eta_s)}  [dim](PID {pid_txt})[/]")
    else:
        eta_s = 0.0
        train_tbl.add_row("Durum", Text("Henuz metrik cekilmedi...", style="dim"))

    hw_tbl = Table.grid(padding=(0, 1))
    hw_tbl.add_column(style="grey74", width=11, no_wrap=True)
    hw_tbl.add_column(no_wrap=True)

    gpu_u = state.get("gpu_util")
    gpu_t = state.get("gpu_temp")
    gpu_p = state.get("gpu_power") or ""
    gpu_txt = f"[bold]{gpu_u}%[/]  │  {gpu_t}°C" + (f"  │  {gpu_p}" if gpu_p else "") if gpu_u is not None else "?"
    hw_tbl.add_row("GPU", gpu_txt)

    vram_used = int(state.get("vram_used") or 0)
    vram_total = int(state.get("vram_total") or 81920) or 1
    vbar = make_bar(vram_used / vram_total * 100, 18, "cyan")
    vbar.append(f"  ({vram_used/1024:.1f}/{vram_total/1024:.1f}G)", style="dim")
    hw_tbl.add_row("VRAM", vbar)

    ram_u = float(state.get("ram_used") or 0.0)
    ram_t = float(state.get("ram_total") or 1.0) or 1.0
    hw_tbl.add_row("RAM / CPU", f"{ram_u:.1f} / {ram_t:.1f} GiB  │  CPU {state.get('cpu_pct', '?')}%")

    d_u = float(state.get("disk_used") or 0.0)
    d_t = float(state.get("disk_total") or 1.0) or 1.0
    hw_tbl.add_row("Disk", f"{d_u:.1f} / {d_t:.1f} GiB")

    rem_h = (CU_BALANCE / CU_PER_HOUR) if CU_PER_HOUR > 0 else 0.0
    end_dt = now + timedelta(hours=rem_h)
    hw_tbl.add_row("Kalan CU", f"[bold]{CU_BALANCE:.2f} CU[/]  ({CU_PER_HOUR:.2f}/sa)  [dim]{CU_SOURCE}[/]")
    cu_time = f"~{fmt_duration(rem_h * 3600)}  ({end_dt.strftime('%d.%m %H:%M')})"
    if metrics and eta_s > 0 and rem_h * 3600 < eta_s:
        est_steps = int(metrics[-1]["step"] + (rem_h * 3600 * metrics[-1].get("tps", 0) / TOKENS_PER_STEP))
        cu_time += f"  [bold yellow](~{est_steps//1000}K)[/]"
    hw_tbl.add_row("CU suresi", cu_time)
    hw_tbl.add_row("Baglanti", f"SSH hata: {ssh_fails}  │  Oturum kayip: {missing_checks}/{MAX_SESSION_MISSING}")

    top_grid.add_row(
        Panel(train_tbl, title="[bold cyan]Egitim Ilerlemesi[/]", box=box.ROUNDED, border_style="grey50", padding=(0, 1)),
        Panel(hw_tbl, title="[bold cyan]Donanim ve Kredi[/]", box=box.ROUNDED, border_style="grey50", padding=(0, 1)),
    )

    # Full-width dual loss charts filling remaining terminal height & width
    usable_w = max(84, console_width - 4)
    half_w = max(38, (usable_w - 4) // 2)
    max_step_val = max((p[0] for p in train_curve), default=0)
    zoom_start = max(4000.0, max_step_val * 0.25) if max_step_val > 6000 else None
    chart_grid = Table.grid(expand=True, padding=(0, 1))
    chart_grid.add_column(ratio=1)
    chart_grid.add_column(ratio=1)
    chart_grid.add_row(
        render_loss_chart(train_curve, val_points, width=half_w, height=chart_h, title_prefix="Tam Kosu"),
        render_loss_chart(
            train_curve, val_points, width=half_w, height=chart_h,
            title_prefix="Zoom (Platosuz Egim)", min_step_filter=zoom_start,
        ),
    )
    chart_panel = Panel(
        chart_grid,
        title="[bold bright_green]Loss Egrisi (Train + Validation)[/]",
        box=box.ROUNDED,
        border_style="grey50",
        padding=(0, 1),
    )

    # Bottom row: equal-height Backup/Mirror and Recent Steps (exactly 5 content lines -> 7 rows)
    bot_grid = Table.grid(expand=True, padding=(0, 1))
    bot_grid.add_column(ratio=1)
    bot_grid.add_column(ratio=1)

    ckpt_tbl = Table.grid(padding=(0, 1))
    ckpt_tbl.add_column(style="grey74", width=11, no_wrap=True)
    ckpt_tbl.add_column(no_wrap=True)
    hf_label = LATEST_HF_CKPT if LATEST_HF_CKPT != "-" else "bekleniyor"
    p_status = pipe["last_status"]
    ckpt_tbl.add_row("HF / Pipe", f"{hf_label}  │  {p_status} ({pipe['drive_count']}/{pipe['hf_deleted']})")
    if p_status in ("INDIRILIYOR", "TEST", "DRIVE_YAZ"):
        ckpt_tbl.add_row("Aktif", f"{pipe['last_ckpt']}  [dim]({p_status.lower()})[/]")
        ckpt_tbl.add_row("Test / SHA", "[dim]isleniyor...[/]")
    else:
        ckpt_tbl.add_row("Son arsiv", f"{pipe['last_ckpt']}  [dim]({pipe['last_sha']})[/]")
        ckpt_tbl.add_row("Test", pipe["last_test"])
    mirror = state.get("mirror_files") or []
    if mirror:
        mtxt = ", ".join(
            f"{m['name'].replace('300m_max-', '').replace('.pt', '')}{'(OK)' if m['ok'] else '(...)'}"
            for m in mirror[-2:]
        )
        ckpt_tbl.add_row("VM mirror", mtxt)
    else:
        ckpt_tbl.add_row("VM mirror", "-")
    raw_up = (state.get("uploader_tail") or "").replace("[uploader]", "").strip()
    if raw_up.startswith("OK:"):
        raw_up = raw_up[3:].strip()
    up_label = f"[bright_green]OK[/]  {raw_up}" if up_ok else "[red]YOK[/]"
    ckpt_tbl.add_row("Uploader", up_label)

    step_tbl = Table(
        box=None,
        show_header=True,
        header_style="bold grey74",
        padding=(0, 1),
        pad_edge=False,
        expand=True,
    )
    step_tbl.add_column("Adim", justify="right", no_wrap=True)
    step_tbl.add_column("Loss", justify="right", style="cyan", no_wrap=True)
    step_tbl.add_column("LR", justify="right", no_wrap=True)
    step_tbl.add_column("Grad", justify="right", no_wrap=True)
    step_tbl.add_column("Tok/s", justify="right", no_wrap=True)
    for m in metrics[-4:]:
        step_tbl.add_row(
            f"{m['step']:,}",
            f"{m['loss']:.4f}",
            f"{m.get('lr', 0):.1e}",
            f"{m.get('gnorm', 0):.3f}",
            f"{m.get('tps', 0):,.0f}",
        )

    bot_grid.add_row(
        Panel(ckpt_tbl, title="[bold yellow]Yedekleme ve Mirror[/]", box=box.ROUNDED, border_style="grey50", padding=(0, 1)),
        Panel(step_tbl, title="[bold cyan]Son Egitim Adimlari[/]", box=box.ROUNDED, border_style="grey50", padding=(0, 1)),
    )

    # Full-width recent 3 benchmark results (bench_vllm_v2)
    bstate = get_bench_state()
    b_status = str(bstate.get("status", "BOSTA"))
    b_active = str(bstate.get("active_ckpt") or "")
    if not bstate.get("enabled", True):
        b_badge = "[dim]KAPALI (--no-bench)[/]"
    elif b_active and b_status not in ("BOSTA", "HATA"):
        b_badge = f"[bold yellow]{b_status}: {b_active}[/]"
    elif b_status == "HATA":
        b_badge = f"[bold red]HATA[/] [dim]{str(bstate.get('last_error', ''))[:40]}[/]"
    else:
        b_badge = "[bright_green]OTO-BEKLEMEDE[/]"

    recent_benches = load_recent_benchmarks(limit=3)
    bench_tbl = Table(
        box=None,
        show_header=True,
        header_style="bold grey74",
        padding=(0, 1),
        pad_edge=False,
        expand=True,
    )
    bench_tbl.add_column("Checkpoint", no_wrap=True)
    bench_tbl.add_column("Adim", justify="right", no_wrap=True)
    bench_tbl.add_column("Ham", justify="right", no_wrap=True)
    bench_tbl.add_column("Δ", justify="right", no_wrap=True)
    bench_tbl.add_column("Norm", justify="right", no_wrap=True)
    bench_tbl.add_column("LM", justify="right", no_wrap=True)
    bench_tbl.add_column("Gram", justify="right", no_wrap=True)
    bench_tbl.add_column("Bilgi", justify="right", no_wrap=True)
    bench_tbl.add_column("Mat", justify="right", no_wrap=True)
    bench_tbl.add_column("Man", justify="right", no_wrap=True)
    bench_tbl.add_column("Kod", justify="right", no_wrap=True)
    bench_tbl.add_column("Uret", justify="right", no_wrap=True)
    bench_tbl.add_column("Bgl", justify="right", no_wrap=True)
    bench_tbl.add_column("Tal", justify="right", no_wrap=True)
    bench_tbl.add_column("Tarih", justify="right", no_wrap=True, style="dim")

    def _color_metric(
        val: float | None,
        prev_val: float | None,
        fmt: str,
        *,
        bold: bool = False,
    ) -> str:
        if val is None:
            return "[dim]-[/]"
        text = fmt.format(val)
        if prev_val is None:
            style = "bold white" if bold else "white"
        elif val > prev_val:
            style = "bold bright_green" if bold else "bright_green"
        elif val < prev_val:
            style = "bold red" if bold else "red"
        else:
            style = "bold grey74" if bold else "grey74"
        return f"[{style}]{text}[/]"

    if recent_benches:
        prev_b: dict | None = None
        for b in recent_benches:
            if prev_b is None:
                delta_str = "[dim]-[/]"
            else:
                dv = b["raw"] - prev_b["raw"]
                dcol = "bright_green" if dv > 0 else ("red" if dv < 0 else "dim")
                delta_str = f"[{dcol}]{dv:+.2f}[/]"
            ts_short = b["generated_at"][5:16].replace("T", " ") if len(b["generated_at"]) >= 16 else "-"
            step_str = f"{int(b['step']):,}" if isinstance(b["step"], int) and b["step"] >= 0 else "-"
            pv = prev_b or {}
            bench_tbl.add_row(
                b["tag"],
                step_str,
                _color_metric(b["raw"], pv.get("raw"), "{:.2f}", bold=True),
                delta_str,
                _color_metric(b["norm"], pv.get("norm"), "{:.4f}"),
                _color_metric(b["lm"], pv.get("lm"), "{:.1f}"),
                _color_metric(b["grammar"], pv.get("grammar"), "{:.1f}"),
                _color_metric(b["knowledge"], pv.get("knowledge"), "{:.1f}"),
                _color_metric(b["math"], pv.get("math"), "{:.1f}"),
                _color_metric(b["logic"], pv.get("logic"), "{:.1f}"),
                _color_metric(b["code"], pv.get("code"), "{:.1f}"),
                _color_metric(b["generation"], pv.get("generation"), "{:.1f}"),
                _color_metric(b["context"], pv.get("context"), "{:.1f}"),
                _color_metric(b["instruction"], pv.get("instruction"), "{:.1f}"),
                ts_short,
            )
            prev_b = b
    else:
        bench_tbl.add_row("[dim]Henuz benchmark sonucu yok.[/]", "", "", "", "", "", "", "", "", "", "", "", "", "", "")

    bench_panel = Panel(
        bench_tbl,
        title=f"[bold cyan]Son 3 Benchmark (bench_vllm_v2)[/]  │  {b_badge}",
        box=box.ROUNDED,
        border_style="grey50",
        padding=(0, 1),
    )

    # Full-width compact events panel with inline footer subtitle (zero extra lines)
    ev_text = Text(no_wrap=True, overflow="ellipsis")
    with UI_LOCK:
        ev_copy = list(EVENTS)[-ev_max_lines:]
    lvl_style = {"OK": "bright_green", "INFO": "cyan", "WARN": "yellow", "ERR": "bold red"}
    for i, (ts, lvl, msg) in enumerate(ev_copy):
        if i:
            ev_text.append("\n")
        ev_text.append(f"{ts} ", style="dim")
        ev_text.append(f"[{lvl:<4}] ", style=lvl_style.get(lvl, "white"))
        ev_text.append(msg)
    if not ev_copy:
        ev_text.append("Henuz olay yok.", style="dim")
    ev_panel = Panel(
        ev_text,
        title="[bold grey74]Son Olaylar[/]",
        subtitle=f"[dim]Ctrl+C: cikis │ SSH: {POLL_INTERVAL}s │ CU: {USAGE_CHECK_INTERVAL}s │ Bench: oto │ {STATE_FILE}[/]",
        box=box.ROUNDED,
        border_style="grey50",
        padding=(0, 1),
    )

    return Group(hdr, top_grid, chart_panel, bot_grid, bench_panel, ev_panel)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Bozkurt 300M Supervisor (SSH + Rich + loss grafigi)")
    ap.add_argument("--once", action="store_true", help="Tek tur canli veri cek, ciz ve cik")
    ap.add_argument("--no-hf", action="store_true", help="HF/Drive senkron is parcacigini baslatma")
    ap.add_argument("--no-bench", action="store_true", help="Otomatik yerel benchmark is parcacigini baslatma")
    ap.add_argument("--interval", type=int, default=POLL_INTERVAL, help="SSH ornekleme araligi (sn)")
    return ap.parse_args()


def main() -> int:
    global POLL_INTERVAL
    args = parse_args()
    POLL_INTERVAL = max(5, args.interval)
    console = Console()

    state = SAVED.get("last_vm_state", {}) if isinstance(SAVED.get("last_vm_state"), dict) else {}
    ssh_fails = 0
    missing_checks = 0

    if not args.no_hf and HF_TOKEN:
        add_event("OK", f"HF-Only aktif ({HF_REPO_ID})")
        threading.Thread(target=hf_worker, daemon=True).start()
    elif args.no_hf:
        add_event("INFO", "HF senkron kapali (--no-hf)")

    if args.no_bench or args.once:
        set_bench_state(enabled=not args.no_bench, status="BOSTA")
    else:
        set_bench_state(enabled=True, status="BOSTA")
        add_event("OK", "Oto benchmark aktif (bench_vllm_v2, yerel GPU)")
        threading.Thread(target=bench_worker, daemon=True).start()

    def tick() -> tuple[dict, str, str, int, int]:
        nonlocal state, ssh_fails, missing_checks
        refresh_cu_usage(force=(CU_LAST_CHECK == 0.0))
        snap, err = fetch_vm_snapshot()
        if snap is not None:
            state = snap
            ssh_fails = 0
            missing_checks = 0
            save_state(state)
            if snap.get("proc"):
                return state, "CALISIYOR", "green", ssh_fails, missing_checks
            return state, "SUREC YOK", "red", ssh_fails, missing_checks

        ssh_fails += 1
        add_event("WARN", f"SSH okunamadi ({ssh_fails}): {err}")
        present = check_session_present()
        if present is False:
            missing_checks += 1
            add_event("ERR", f"Oturum listede yok ({missing_checks}/{MAX_SESSION_MISSING})")
            if missing_checks >= MAX_SESSION_MISSING:
                try_recover_a100()
                missing_checks = 0
        elif present is True:
            missing_checks = 0
        save_state(state)
        return state, "SSH BEKLIYOR", "yellow", ssh_fails, missing_checks

    if args.once:
        st, lbl, col, sf, mc = tick()
        console.print(build_dashboard(st, lbl, col, sf, mc, console.size.width or 120, console.size.height or 42))
        return 0 if sf == 0 else 1

    st, lbl, col, sf, mc = tick()
    with Live(
        build_dashboard(st, lbl, col, sf, mc, console.size.width or 120, console.size.height or 42),
        console=console,
        refresh_per_second=1,
        screen=True,
        vertical_overflow="crop",
    ) as live:
        try:
            while True:
                time.sleep(POLL_INTERVAL)
                st, lbl, col, sf, mc = tick()
                live.update(build_dashboard(st, lbl, col, sf, mc, console.size.width or 120, console.size.height or 42))
        except KeyboardInterrupt:
            save_state(state)
    console.print("[dim]Supervisor kapatildi, durum kaydedildi.[/]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
