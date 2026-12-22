# A100 (tarayıcı) 150M pretraining hücreleri

CLI oturumu olmadan, Colab web arayüzünde çalıştırmak için. Kod GitHub'dan
çekilir, veri HF private repodan indirilir, `vm_setup.py` eğitimi ve checkpoint
senkronunu başlatır. **Hücre 1 idempotenttir**: VM sıfırlanırsa aynı hücreyi
tekrar çalıştırmak eğitimi en son checkpoint'tan sürdürür.

## Hücre 1 - kurulum + başlatma

```python
#@title Bozkurt 150M - A100 kurulum ve baslatma
HF_TOKEN = ""  #@param {type:"string"}  # C:\Users\agnes\.cache\huggingface\token icerigi
import os, shutil, subprocess, sys

ROOT = "/content/bozkurt"
WORK = "/content/work"

if not os.path.isdir(ROOT):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/alztrk/bozkurt.git", ROOT], check=True)
subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=False)
os.makedirs(WORK, exist_ok=True)
assert HF_TOKEN, "HF_TOKEN bos: token dosyasindan yapistir"

from huggingface_hub import snapshot_download
data_path = "/content/data/tokenized_v7"
if not os.path.isdir(data_path):
    print("veri indiriliyor (33 GB)...", flush=True)
    snapshot_download("alztrk/bozkurt-v7-tokenized", repo_type="dataset",
                      token=HF_TOKEN, allow_patterns=["tokenized_v7/**"],
                      local_dir="/content/data")
vocab_path = f"{ROOT}/data/v6_tokenizer/final_bpe_16k.vocab"
if not os.path.exists(vocab_path):
    snapshot_download("alztrk/bozkurt-v7-tokenized", repo_type="dataset",
                      token=HF_TOKEN, allow_patterns=["tokenizer/**"],
                      local_dir="/content/data")
    os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
    shutil.copy2("/content/data/tokenizer/final_bpe_16k.vocab", vocab_path)

env = dict(os.environ,
    HF_TOKEN=HF_TOKEN,
    TRAIN_MODEL_SIZE="150m", TRAIN_BATCH_SIZE="32", TRAIN_SEQ_LEN="512",
    TRAIN_STEPS="90000", TRAIN_LR="1e-3", TRAIN_WARMUP="1000",
    TRAIN_COMPILE="1", TRAIN_INTERVAL="1000",
    TRAIN_OUTPUT=f"{WORK}/150m_pretrain.pt",
    CKPT_REPO="alztrk/bozkurt-150m-pretrain")
subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
               env=env, check=False)
```

## Hücre 2 - durum

```python
#@title Durum
!python /content/bozkurt/scripts/colab_train/vm_status.py
!tail -3 /content/work/train.log
```

## Hücre 3 - bekçi (isteğe bağlı, sekmeyi açık tutar)

Eğitim süreci düşerse kaldırır; sekme açık kaldığı sürece boşta kopma da olmaz.
Durdurmak için hücreyi interrupt et.

```python
#@title Bekci - egitim duserse yeniden baslatir
import subprocess, sys, time
assert "env" in globals(), "once 1. hucreyi calistir"
while True:
    out = subprocess.run([sys.executable,
                          "/content/bozkurt/scripts/colab_train/vm_status.py"],
                         capture_output=True, text=True).stdout.strip()
    print(time.strftime("%H:%M:%S"), out.splitlines()[-1] if out else "durum yok",
          flush=True)
    if out and '"needs_relaunch": true' in out:
        subprocess.run([sys.executable,
                        "/content/bozkurt/scripts/colab_train/vm_setup.py"],
                       env=env, check=False)
    time.sleep(300)
```

## Notlar

- A100 40GB'de 150M + batch 32x512 rahat sığar; OOM olursa hücre 1'de
  `TRAIN_BATCH_SIZE="16"` yap (adım başına token yarıya iner, `TRAIN_STEPS`i
  ikiye katla).
- Checkpoint'ler `/content/work/mirror` üzerinden
  `alztrk/bozkurt-150m-pretrain` reposuna senkronlanır; VM düşse bile kayıp yok.
- Süre: ~100K token/sn beklentisiyle 90.000 adım (~1,5B token) yaklaşık
  4 saatlik A100 kredisine denk gelir.
