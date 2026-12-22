"""150M kosusu icin bekci: egitim duserse vm_setup ile yeniden baslatir.

colab exec --timeout 0 ile arka planda calisir; kernel mesgul kaldigi surece
oturum bosta kopmaz. Durdurmak icin surec sonlandirilir.
"""
import os
import subprocess
import sys
import time

WORK = "/content/work"
ROOT = "/content/bozkurt"
STEPS = os.environ.get("TRAIN_STEPS", "500000")

env = dict(
    os.environ,
    TRAIN_MODEL_SIZE="150m", TRAIN_BATCH_SIZE="32", TRAIN_SEQ_LEN="512",
    TRAIN_STEPS=STEPS, TRAIN_LR="1e-3", TRAIN_WARMUP="1000",
    TRAIN_COMPILE="1", TRAIN_INTERVAL="1000",
    TRAIN_OUTPUT=f"{WORK}/150m_pretrain.pt",
    CKPT_REPO="alztrk/bozkurt-150m-pretrain",
)

# Kernel hucresi olarak kosarken VM'i mesgul tutar (bosta kopmayi onler);
# sinirli omur sayesinde kontrol periyodik olarak ana ajana geri doner.
deadline = time.time() + float(os.environ.get("MAX_HOURS", "2")) * 3600
while time.time() < deadline:
    out = subprocess.run(
        [sys.executable, f"{ROOT}/scripts/colab_train/vm_status.py"],
        capture_output=True, text=True).stdout.strip()
    print(time.strftime("%H:%M:%S"),
          out.splitlines()[-1] if out else "durum alinamadi", flush=True)
    if '"needs_relaunch": true' in out:
        print("egitim durmus; yeniden baslatiliyor", flush=True)
        subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
                       env=env, check=False)
    time.sleep(300)
