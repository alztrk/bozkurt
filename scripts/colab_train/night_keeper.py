"""Gece bekcisi: uzun devam egitimini canli tutar, duserse auto-resume ile yeniden baslatir.

Tek kernel icinde calisir: her 5 dakikada bir surec kontrolu; olu ise vm_setup
yeniden cagrilir (checkpoint'ten auto-resume). Sure bitince (varsayilan 10 saat)
veya egitim hedef adima ulasinca cikar.
"""
import json
import os
import subprocess
import sys
import time

ROOT = "/content/bozkurt"
WORK = "/content/work"
STATE = f"{WORK}/state_mid.json"
OUTPUT = f"{WORK}/50m_mid.pt"
MAX_HOURS = float(os.environ.get("KEEPER_HOURS", "10"))

env = dict(
    os.environ,
    TRAIN_BATCH_SIZE="32",
    TRAIN_SEQ_LEN="2048",
    TRAIN_STEPS="76294",       # 3052 (mid) + 73242 ~ toplam 5,0B token
    TRAIN_LR="3e-4",
    TRAIN_WARMUP="100",
    TRAIN_COMPILE="1",
    TRAIN_INTERVAL="5000",
    TRAIN_OUTPUT=OUTPUT,
    TRAIN_MIRROR_DIR=f"{WORK}/mirror_mid",
    TRAIN_STATE=STATE,
    TRAIN_LOG=f"{WORK}/train_mid.log",
    TRAIN_INIT_FROM=f"{WORK}/50m_pretrain.pt",
    CKPT_REPO="alztrk/bozkurt-50m-mid-v2",
)

deadline = time.time() + MAX_HOURS * 3600
rounds = int(MAX_HOURS * 3600 / 300)
for _ in range(rounds):
    if time.time() > deadline:
        break
    pid = None
    if os.path.exists(STATE):
        try:
            pid = int(json.load(open(STATE))["pid"])
        except Exception:
            pid = None
    alive = bool(pid) and os.path.exists(f"/proc/{pid}")
    if not alive:
        print(f"{time.strftime('%H:%M:%S')} surec yok/oldu - vm_setup ile devam", flush=True)
        subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
                       env=env, check=False)
    else:
        # hedefe ulasti mi?
        step = 0
        metrics = f"{WORK}/50m_mid.metrics.jsonl"
        if os.path.exists(metrics):
            for line in reversed(open(metrics, errors="replace").read().splitlines()):
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if rec.get("event") == "train":
                    step = rec["step"]
                    break
        print(f"{time.strftime('%H:%M:%S')} canli pid {pid} adim {step}", flush=True)
        if step >= 76294:
            print("hedef adima ulasildi", flush=True)
            break
    time.sleep(300)
print("bekci cikti", flush=True)
