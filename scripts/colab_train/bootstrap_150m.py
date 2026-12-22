"""Taze A100 VM'inde 150M kosusunu HF aynasindan surdurur.

Kod GitHub'dan klonlanir (yoksa), vm_setup veriyi indirir, ayna checkpoint'ini
geri alir ve egitimi kaldigi yerden baslatir (auto-resume).
"""
import os
import subprocess
import sys

ROOT = "/content/bozkurt"
if not os.path.isdir(ROOT):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/alztrk/bozkurt.git", ROOT], check=False)
subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=False)

env = dict(
    os.environ,
    TRAIN_MODEL_SIZE="150m", TRAIN_BATCH_SIZE="32", TRAIN_SEQ_LEN="512",
    TRAIN_STEPS="500000", TRAIN_LR="1e-3", TRAIN_WARMUP="1000",
    TRAIN_COMPILE="1", TRAIN_INTERVAL="1000",
    TRAIN_OUTPUT="/content/work/150m_pretrain.pt",
    CKPT_REPO="alztrk/bozkurt-150m-pretrain",
)
subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
               env=env, check=False)
