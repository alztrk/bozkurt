"""Checkpoint esiginde egitimi durdurur, A100'de FA2 A/B'sini kosar, kazananla devam eder.

Akis:
  1) metrics'te step >= esik olana kadar bekle (checkpoint yazilmis olsun),
  2) SIGTERM ile durdur (kayip <= esik-asimi, checkpoint'tan devam edilir),
  3) ab_flash_attention.py (seq 512/2048, batch 32),
  4) flash 2048'de varsayilani >%2 geciyorsa BOZKURT_SDPA_BACKEND=flash ile
     vm_setup uzerinden devam, aksi halde varsayilanla devam.
"""
import json
import os
import signal
import subprocess
import sys
import time

WORK = "/content/work"
ROOT = "/content/bozkurt"
THRESHOLD = int(os.environ.get("FA2_THRESHOLD", "10020"))
TARGET_STEPS = os.environ.get("TRAIN_STEPS", "76294")

state = json.load(open(f"{WORK}/state_mid.json"))
pid = int(state["pid"])

# VM'deki kod guncel olsun (ab_flash_attention.py bu oturumda eklendi)
subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=False)


def last_step() -> int:
    recs = []
    for line in open(f"{WORK}/50m_mid.metrics.jsonl", errors="replace"):
        try:
            recs.append(json.loads(line))
        except Exception:
            pass
    tr = [r for r in recs if r.get("event") == "train"]
    return tr[-1]["step"] if tr else 0


step = last_step()
for _ in range(120):
    if step >= THRESHOLD:
        break
    time.sleep(30)
    step = last_step()
print("durduruluyor: step", step, flush=True)

if os.path.exists(f"/proc/{pid}"):
    os.kill(pid, signal.SIGTERM)
    for _ in range(60):
        if not os.path.exists(f"/proc/{pid}"):
            break
        time.sleep(2)
print("egitim durdu (checkpoint'tan devam edilecek)", flush=True)
time.sleep(5)

env = dict(os.environ, PYTHONPATH=f"{ROOT}/src")
proc = subprocess.run(
    [sys.executable, f"{ROOT}/scripts/colab_train/ab_flash_attention.py",
     "--seq", "512", "2048", "--steps", "30", "--batch", "32",
     "--out", f"{WORK}/ab_flash.json"],
    env=env, capture_output=True, text=True)
print(proc.stdout[-2000:], flush=True)
print(proc.stderr[-500:], flush=True)

rows = []
if os.path.exists(f"{WORK}/ab_flash.json"):
    rows = json.load(open(f"{WORK}/ab_flash.json"))
by = {}
for row in rows:
    if row.get("seq") == 2048 and "tok_s" in row:
        by[row["backend"]] = row["tok_s"]
base, flash = by.get("varsayilan"), by.get("FLASH_ATTENTION")
use_flash = bool(base and flash and flash > base * 1.02)
print(json.dumps({"seq2048": by, "flash_kullan": use_flash}, indent=1), flush=True)

env = dict(
    os.environ,
    TRAIN_BATCH_SIZE="32", TRAIN_SEQ_LEN="2048", TRAIN_STEPS=TARGET_STEPS,
    TRAIN_LR="3e-4", TRAIN_WARMUP="100", TRAIN_COMPILE="1", TRAIN_INTERVAL="5000",
    TRAIN_OUTPUT=f"{WORK}/50m_mid.pt", TRAIN_MIRROR_DIR=f"{WORK}/mirror_mid",
    TRAIN_STATE=f"{WORK}/state_mid.json", TRAIN_LOG=f"{WORK}/train_mid.log",
    TRAIN_INIT_FROM=f"{WORK}/50m_pretrain.pt",
    CKPT_REPO="alztrk/bozkurt-50m-mid-v2",
)
if use_flash:
    env["BOZKURT_SDPA_BACKEND"] = "flash"
subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
               env=env, check=False)
print("devam edildi; BOZKURT_SDPA_BACKEND =", env.get("BOZKURT_SDPA_BACKEND", "varsayilan"),
      flush=True)
