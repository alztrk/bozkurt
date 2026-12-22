"""A100 uzerinde 150M pretraining'i uretim tarifiyle baslatir.

Tarif (50M'de olculen ayarlarin aynisi): batch 32 x 512 (16K token/adim),
torch.compile default, SF AdamW lr 1e-3 (150M icin uretim varsayilani),
sqrt_d gomme, rope-cache, bf16.

Kullanim (WSL, HF_TOKEN ortamda):
    colab exec -s a100-web --env HF_TOKEN=... -f start_150m_a100.py
"""
import os
import subprocess
import sys

WORK = "/content/work"
ROOT = "/content/bozkurt"

subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=False)

env = dict(
    os.environ,
    TRAIN_MODEL_SIZE="150m",
    TRAIN_BATCH_SIZE="32",
    TRAIN_SEQ_LEN="512",
    TRAIN_STEPS=os.environ.get("TRAIN_STEPS", "90000"),
    TRAIN_LR=os.environ.get("TRAIN_LR", "1e-3"),
    TRAIN_WARMUP="1000",
    TRAIN_COMPILE="1",
    TRAIN_INTERVAL=os.environ.get("TRAIN_INTERVAL", "1000"),
    TRAIN_OUTPUT=f"{WORK}/150m_pretrain.pt",
    TRAIN_MIRROR_DIR=f"{WORK}/mirror_150m",
    TRAIN_STATE=f"{WORK}/state_150m.json",
    TRAIN_LOG=f"{WORK}/train_150m.log",
    CKPT_REPO=os.environ.get("CKPT_REPO", "alztrk/bozkurt-150m-pretrain"),
)
subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
               env=env, check=True)
