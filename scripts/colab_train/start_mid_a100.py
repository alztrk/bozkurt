"""1B checkpoint'ten midtraining (baglam 2048) baslatir - yeni faz, sifirdan degil.

Baglami 512 -> 2048 uzatir (config max_seq_len 2048, YaRN gerekmez), dusuk LR'li
taze Schedule-Free fazi ile. Eski pretraining senkronunu durdurur; checkpointler
ayri repoya (mid) ve ayri mirror dizinine yazilir.
"""
import os
import signal
import subprocess
import sys

WORK = "/content/work"
ROOT = "/content/bozkurt"

pid_file = os.path.join(WORK, "sync.pid")
if os.path.exists(pid_file):
    try:
        os.kill(int(open(pid_file).read().strip()), signal.SIGTERM)
        print("eski senkron durduruldu", flush=True)
    except OSError:
        pass

subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=False)

env = dict(
    os.environ,
    TRAIN_BATCH_SIZE="32",
    TRAIN_SEQ_LEN="2048",
    TRAIN_STEPS="3052",          # 3052 x 65536 ~ 200M token
    TRAIN_LR="3e-4",
    TRAIN_WARMUP="100",
    TRAIN_COMPILE="1",
    TRAIN_INTERVAL="500",
    TRAIN_OUTPUT=f"{WORK}/50m_mid.pt",
    TRAIN_MIRROR_DIR=f"{WORK}/mirror_mid",
    TRAIN_STATE=f"{WORK}/state_mid.json",
    TRAIN_LOG=f"{WORK}/train_mid.log",
    TRAIN_INIT_FROM=f"{WORK}/50m_pretrain.pt",
    CKPT_REPO="alztrk/bozkurt-50m-mid-v2",
)
subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
               env=env, check=True)
