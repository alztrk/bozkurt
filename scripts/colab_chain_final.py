"""Colab A100: v5 bitince final degerlendirme + SFT zinciri, sonra ternary zinciri.

Sira: export slim -> holdout kategori eval (CPU) -> insan degerlendirmesi (CPU)
-> MC likelihood (CPU) -> SFT 1ep/2ep (GPU, colab_sft_v5.py) -> ternary zinciri.
Her adim loglanir; biri basarisiz olsa da zincir diger adimlarla surer.
Oturum kapatilmaz.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
V5_PID_FILE = Path("/content/train_v5.pid")
PID_FILE = Path("/content/chain_final.pid")
LOG_FILE = Path("/content/chain_final.log")


def log(msg: str) -> None:
    with open(LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")


def run_step(name: str, script: str, env_extra: dict | None = None, timeout: int = 3600) -> None:
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    if env_extra:
        env.update(env_extra)
    log(f"ADIM basliyor: {name} ({script})")
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / script)],
                          env=env, capture_output=True, text=True, timeout=timeout)
    tail = (proc.stdout or "")[-1500:]
    err = (proc.stderr or "")[-1500:]
    log(f"ADIM bitti: {name} rc={proc.returncode} sure={time.time()-t0:.0f}s\n{tail}\n{err}")
    print(f"{name} rc={proc.returncode}", flush=True)


def worker() -> int:
    log("final zinciri basladi; v5 bekleniyor")
    if V5_PID_FILE.exists():
        v5_pid = V5_PID_FILE.read_text().strip()
        while subprocess.run(["kill", "-0", v5_pid], capture_output=True).returncode == 0:
            time.sleep(60)
        log(f"v5 pid={v5_pid} bitti")
    run_step("export", "colab_export_v5.py", timeout=900)
    run_step("kategori-eval", "colab_eval_v5.py", {"EVAL_DEVICE": "cpu"}, timeout=3600)
    run_step("insan-eval", "colab_v5_human_eval.py", timeout=3600)
    run_step("mc-eval", "colab_v5_mc_eval.py", timeout=1800)
    run_step("sft", "colab_sft_v5.py", timeout=7200)
    log("ternary zinciri baslatiliyor")
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/colab_chain_ternary.py")],
                          capture_output=True, text=True, timeout=300)
    log(f"ternary zincir launcher rc={proc.returncode} out={proc.stdout[-500:]} err={proc.stderr[-500:]}")
    print("FINAL_ZINCIR_TAMAM", flush=True)
    return 0


def main() -> int:
    if "--worker" in sys.argv:
        return worker()
    if PID_FILE.exists():
        pid = PID_FILE.read_text().strip()
        alive = subprocess.run(["kill", "-0", pid], capture_output=True).returncode == 0
        print(f"mevcut zincir pid={pid} alive={alive}", flush=True)
        if alive:
            return 0
    with open(LOG_FILE, "ab") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "/content/bozkurt_test/scripts/colab_chain_final.py", "--worker"],
            stdout=log_fh, stderr=log_fh, start_new_session=True)
    PID_FILE.write_text(str(proc.pid))
    print(f"final zinciri baslatildi pid={proc.pid} log={LOG_FILE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
