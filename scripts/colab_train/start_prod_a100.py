"""A100 uzerinde 50M pretraining'i optimal tarifle SIFIRDAN baslatir.

Tarif (bu oturumda olculdu): batch 32 x 512 (16K token/adim), torch.compile
default (~303K tok/s), SF AdamW lr 1,5e-3. Eski kosunun is/checkpoint
dosyalari temizlenir; checkpoint yeni repoya (v2) senkronlanir.
"""
import os
import shutil
import signal
import subprocess
import sys

WORK = "/content/work"
ROOT = "/content/bozkurt"

# eski senkron surecini durdur (eski repoya yaziyordu)
pid_file = os.path.join(WORK, "sync.pid")
if os.path.exists(pid_file):
    try:
        os.kill(int(open(pid_file).read().strip()), signal.SIGTERM)
        print("eski senkron durduruldu", flush=True)
    except OSError:
        pass
    os.remove(pid_file)

# eski kosunun artiklarini temizle (sifirdan egitim)
for name in ("mirror", "50m_pretrain.pt", "50m_pretrain.metrics.jsonl",
             "state.json"):
    path = os.path.join(WORK, name)
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.exists(path):
        os.remove(path)

subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=False)

env = dict(
    os.environ,
    TRAIN_BATCH_SIZE="32",
    TRAIN_STEPS="61035",       # 61035 x 16384 ~ 1,0B token
    TRAIN_LR="1.5e-3",
    TRAIN_COMPILE="1",
    CKPT_REPO="alztrk/bozkurt-50m-pretrain-v2",
)
subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
               env=env, check=True)
