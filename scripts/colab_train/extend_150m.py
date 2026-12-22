"""150M kosusunu daha yuksek adim hedefiyle surdurur (kredinin sonuna kadar).

Mevcut egitim PID'ini tam adimla durdurur (agac kesme yok), bekler, sonra
vm_setup'i TRAIN_STEPS=GENISLET ile kosar: mirror'daki son checkpoint'tan
auto-resume eder. Schedule-Free'ta LR zamanlamasi olmadigi icin toplam adim
hedefini buyutmek egriyi bozmaz.
"""
import json
import os
import signal
import subprocess
import sys
import time

WORK = "/content/work"
ROOT = "/content/bozkurt"
STEPS = os.environ.get("TRAIN_STEPS", "500000")

state = json.load(open(f"{WORK}/state.json"))
pid = int(state["pid"])
if os.path.exists(f"/proc/{pid}"):
    os.kill(pid, signal.SIGTERM)
    for _ in range(60):
        if not os.path.exists(f"/proc/{pid}"):
            break
        time.sleep(2)
print("egitim durdu (PID", pid, "); checkpoint'tan devam edilecek", flush=True)
time.sleep(5)

env = dict(
    os.environ,
    TRAIN_MODEL_SIZE="150m", TRAIN_BATCH_SIZE="32", TRAIN_SEQ_LEN="512",
    TRAIN_STEPS=STEPS, TRAIN_LR="1e-3", TRAIN_WARMUP="1000",
    TRAIN_COMPILE="1", TRAIN_INTERVAL="1000",
    TRAIN_OUTPUT=f"{WORK}/150m_pretrain.pt",
    CKPT_REPO="alztrk/bozkurt-150m-pretrain",
)
subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
               env=env, check=False)
