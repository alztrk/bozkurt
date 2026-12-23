"""150M SFT'yi A100 VM'de baslatir (on egitim bittikten sonra calistirilir).

Akis:
  1. /content/work/mirror'daki en yeni checkpoint secilir (on egitim sonucu)
  2. SFT verisi yoksa build_sft_data ile uretilir (Dolly-15k, V7 sozlugu)
  3. train.py completion-only SFT calistirir (### Instruction / ### Response)
  4. Sonuc eval_model.py ile degerlendirilir (BPB, gramer, uretim, bilgi)
  5. Checkpoint mirror'a kopyalanir; pull otomasyonu 'sft' adli dosyalari her
     zaman tam .pt olarak arsivler.

On kosul: on egitim bekcileri durdurulmus olmali (tek GPU kurali).
Ortam degiskenleri: SFT_STEPS (1200), SFT_LR (1e-4), SFT_BATCH (8).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path("/content/work")
ROOT = Path("/content/bozkurt")
VOCAB = ROOT / "data/v6_tokenizer/final_bpe_16k.vocab"
SFT_DATA = ROOT / "data/sft_v7"  # tum karisim (en, tr, tr2_*, oh, orca, ...)
OUT = WORK / "sft_150m.pt"
STEPS = os.environ.get("SFT_STEPS", "1200")  # ~6 epoch x ~3,3M token
LR = os.environ.get("SFT_LR", "1e-4")
BATCH = os.environ.get("SFT_BATCH", "8")

running = subprocess.run(["pgrep", "-af", "bozkurt.train"],
                         capture_output=True, text=True).stdout.strip()
if running:
    raise SystemExit(f"egitim calisiyor; once durdur:\n{running}")

mirror = sorted((WORK / "mirror").glob("*.pt"),
                key=lambda p: int(p.stem.split("step")[-1]) if "step" in p.stem else -1)
if not mirror:
    raise SystemExit("mirror'da checkpoint yok")
init = mirror[-1]
print("init:", init, flush=True)

if not SFT_DATA.is_dir():
    print("SFT verisi uretiliyor...", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/build_sft_data.py"),
                    "--out", str(SFT_DATA)], check=True)

env = dict(os.environ, PYTHONPATH=str(ROOT / "src"),
           # A100 olcumu: enable_gqa 1,7x (bkz. attention.py _GQA_NATIVE).
           BOZKURT_SDPA_GQA=os.environ.get("BOZKURT_SDPA_GQA", "1"))
resume_args = (["--auto-resume"] if OUT.exists()
               else ["--init-from", str(init)])
subprocess.run(
    [sys.executable, "-m", "bozkurt.train",
     "--model-size", "150m", "--data", str(SFT_DATA),
     "--vocab", str(VOCAB), "--completion-only",
     *resume_args, "--output", str(OUT),
     "--steps", STEPS, "--learning-rate", LR,
     "--lr-schedule", "cosine", "--warmup-steps", "20",
     "--batch-size", BATCH, "--sequence-length", "2048",
     # Pretrain ile ayni calisma kosullari: embedding olcegi ve RoPE cache
     # verilmezse SFT farkli ileri hesap kullanir (olculmus tuzak).
     "--embedding-scale", "sqrt_d", "--rope-cache",
     "--compile",
     "--checkpoint-interval", "200"],
    env=env, check=True)

subprocess.run([sys.executable, str(ROOT / "scripts/colab_train/eval_model.py"),
                str(OUT), "--out", str(ROOT / "data/notes/eval-sft-150m.json")],
               env=env, check=False)

payload_step = ""
try:
    import torch
    payload_step = str(torch.load(OUT, map_location="cpu", weights_only=True,
                                  mmap=True).get("step", ""))
except Exception as exc:  # noqa: BLE001
    print("adim okunamadi:", exc, flush=True)
target = WORK / "mirror" / "sft_150m-final.pt"
shutil.copy2(OUT, target)
(WORK / "sft_meta.json").write_text(json.dumps({"step": payload_step,
                                               "mirror": str(target)}))
print("bitti:", OUT, "-> adim", payload_step, flush=True)
