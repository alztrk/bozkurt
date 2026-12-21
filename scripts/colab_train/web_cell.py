"""Colab web notebook icin TEK hucre: her seyi kurar, baslatir, dogrular.

Kullanim: bu dosyanin tamamini notebook'a bir hucre olarak yapistir ve calistir.
HF_TOKEN ortam degiskeninden (Colab Secrets) ya da userdata'dan okunur.
Tekrar calistirmak guvenlidir: eski kosu durdurulur, checkpoint'ten devam eder.
"""
import os
import shutil
import sys
import time

ip = get_ipython()  # noqa: F821 - yalniz notebook'ta tanimli
sh = ip.system
out = ip.getoutput

os.environ["BOZKURT_SF_BUILD"] = "1"
os.environ["PYTHONPATH"] = "/content/bozkurt/src"
TOKEN = os.environ.get("HF_TOKEN", "")
if not TOKEN:
    raise SystemExit("[hucre] HF_TOKEN ortam degiskeni yok - Colab Secrets'taki HF_TOKEN'i ortama aktar")
os.environ["HF_TOKEN"] = TOKEN
print("[hucre] HF token:", "hazir")

sh("test -d /content/bozkurt || git clone --depth 1 "
   "https://github.com/alztrk/bozkurt /content/bozkurt")
sh("python -c 'import ninja' 2>/dev/null || pip install -q ninja")
print("[hucre] ninja:", "hazir" if out("python -c 'import ninja; print(1)'") else "YOK")

# eski egitim varsa durdur; --auto-resume checkpoint'ten devam eder
killed = out("pkill -f '[b]ozkurt.train --data' && echo oldu || true")
print("[hucre] eski egitim:", killed or "yoktu")
time.sleep(2)

from huggingface_hub import snapshot_download  # noqa: E402

DATA = "/content/data"
if not os.path.isdir(f"{DATA}/tokenized_v7"):
    print("[hucre] tokenized_v7 indiriliyor (33 GB):", flush=True)
    snapshot_download(
        "alztrk/bozkurt-v7-tokenized", repo_type="dataset", token=TOKEN,
        allow_patterns=["tokenized_v7/**"], local_dir=DATA)
else:
    print("[hucre] tokenized_v7 zaten var")

VOCAB = "/content/bozkurt/data/v6_tokenizer/final_bpe_16k.vocab"
if not os.path.exists(VOCAB):
    snapshot_download(
        "alztrk/bozkurt-v7-tokenized", repo_type="dataset", token=TOKEN,
        allow_patterns=["tokenizer/**"], local_dir=DATA)
    os.makedirs(os.path.dirname(VOCAB), exist_ok=True)
    shutil.copy2(f"{DATA}/tokenizer/final_bpe_16k.vocab", VOCAB)

WORK = "/content/work"
os.makedirs(f"{WORK}/mirror", exist_ok=True)
try:
    snapshot_download(
        "alztrk/bozkurt-50m-pretrain", repo_type="dataset", token=TOKEN,
        allow_patterns=["mirror/*"], local_dir=WORK)
except Exception as exc:  # ilk kosuda ayna bos
    print("[hucre] checkpoint aynasi bos:", type(exc).__name__)

train = (
    f"cd /content/bozkurt && nohup {sys.executable} -m bozkurt.train "
    f"--data {DATA}/tokenized_v7 --vocab {VOCAB} --model-size 50m "
    "--steps 244141 --batch-size 8 --sequence-length 512 --precision bf16 "
    "--optimizer schedule_free --native-sf --embedding-scale sqrt_d "
    "--learning-rate 1e-3 --sf-beta1 0.9 --sf-beta2 0.998 --warmup-steps 1000 "
    "--rope-cache --eval-interval 5000 --eval-batches 10 --checkpoint-interval 5000 "
    f"--output {WORK}/50m_pretrain.pt "
    f"--checkpoint-mirror-dir {WORK}/mirror --checkpoint-mirror-keep 2 "
    f"--auto-resume > {WORK}/train.log 2>&1 < /dev/null & echo egitim PID $!"
)
print(sh(train))

os.environ.update(CKPT_REPO="alztrk/bozkurt-50m-pretrain",
                  MIRROR=f"{WORK}/mirror", WORK=WORK)
if not out("pgrep -f '[v]m_ckpt_sync' || true"):
    print(sh(f"cd /content/bozkurt && nohup {sys.executable} "
             f"scripts/colab_train/vm_ckpt_sync.py "
             f"> {WORK}/sync.log 2>&1 < /dev/null & echo senkron PID $!"))
else:
    print("[hucre] senkron zaten calisiyor")

time.sleep(25)
print("[hucre] ilk loglar:")
sh(f"tail -n 60 {WORK}/train.log")
sh(f"grep -q 'uzantisi yuklenemedi' {WORK}/train.log 2>/dev/null "
   "&& echo '!! UYARI: native SF yuklenemedi' "
   "|| echo '[hucre] native SF yolu acik (uyari yok)'")
print("[hucre] canli izleme: yeni hucrede  !tail -f /content/work/train.log")
