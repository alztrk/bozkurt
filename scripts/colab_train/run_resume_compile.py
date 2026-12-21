"""A100'de compile + safetensors resume testini ve inference ihracini kosar."""
import os
import subprocess
import sys

ROOT = "/content/bozkurt"
WORK = "/content/work"
subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=False)

env = dict(
    os.environ,
    PYTHONPATH=f"{ROOT}/src",
    RESUME_CHECK_COMPILE="1",
    RESUME_CHECK_TMP=f"{WORK}/resume_check",
    RESUME_CHECK_DATA="/content/data/tokenized_v7",
    RESUME_CHECK_VOCAB=f"{ROOT}/data/v6_tokenizer/final_bpe_16k.vocab",
)

print("[1] compile + safetensors resume", flush=True)
proc = subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/resume_check.py"],
                      env=env, capture_output=True, text=True)
print(proc.stdout[-2500:], flush=True)
if proc.returncode != 0:
    print("STDERR:", proc.stderr[-600:], flush=True)

print("[0] inference checkpoint", flush=True)
proc2 = subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/export_inference.py",
                        f"{WORK}/50m_pretrain.pt",
                        "--out", f"{WORK}/50m_inference.safetensors"],
                       env=env, capture_output=True, text=True)
print(proc2.returncode, proc2.stdout[-400:], proc2.stderr[-300:], flush=True)
