"""Colab web notebook icin TEK hucre: veriyi indir, egitimi baslat, loglari bas.

Kullanim: bu dosyanin tamamini notebook'a bir hucre olarak yapistir ve calistir.
HF_TOKEN ortam degiskeninden okunur (Colab Secrets'a kaydettiysen otomatik gelir;
gelmiyorsa userdata'dan okunur). `!` sihirleri yerine get_ipython().system
kullanildigi icin dosya normal Python olarak da gecerli kalir.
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
TOKEN = os.environ.get("HF_TOKEN")
if not TOKEN:
    from google.colab import userdata
    TOKEN = userdata.get("HF_TOKEN")
os.environ["HF_TOKEN"] = TOKEN
print("[hucre] HF token:", "hazir" if TOKEN else "YOK")

sh("test -d /content/bozkurt || git clone --depth 1 "
   "https://github.com/alztrk/bozkurt /content/bozkurt")
sh("python -c 'import ninja' 2>/dev/null || pip install -q ninja")

from huggingface_hub import snapshot_download  # noqa: E402

DATA = "/content/data"
if not os.path.isdir(f"{DATA}/tokenized_v7"):
    print("[hucre] tokenized_v7 indiriliyor (33 GB) - ilerleme cubuklari:", flush=True)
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
os.makedirs(WORK, exist_ok=True)
try:
    print("[hucre] checkpoint aynasi indiriliyor", flush=True)
    snapshot_download(
        "alztrk/bozkurt-50m-pretrain", repo_type="dataset", token=TOKEN,
        allow_patterns=["mirror/*"], local_dir=WORK)
    print("[hucre] ayna:", sorted(p for p in os.listdir(f"{WORK}/mirror"))[-2:])
except Exception as exc:  # ilk kosuda repo bos olabilir
    print("[hucre] checkpoint aynasi yok:", type(exc).__name__)

# --- egitim (arka planda; hücre kesilse bile oturum boyunca surer) ----------
running = out("pgrep -f '[b]ozkurt.train --data' || true")
if running:
    print("[hucre] egitim zaten calisiyor, PID:", running)
else:
    train = (
        f"cd /content/bozkurt && nohup {sys.executable} -m bozkurt.train "
        f"--data {DATA}/tokenized_v7 --vocab {VOCAB} --model-size 50m "
        "--steps 244141 --batch-size 8 --sequence-length 512 --precision bf16 "
        "--optimizer schedule_free --native-sf --embedding-scale sqrt_d "
        "--learning-rate 1e-3 --sf-beta1 0.9 --sf-beta2 0.998 --warmup-steps 1000 "
        "--rope-cache --eval-interval 5000 --eval-batches 10 "
        "--checkpoint-interval 5000 "
        f"--output {WORK}/50m_pretrain.pt "
        f"--checkpoint-mirror-dir {WORK}/mirror --checkpoint-mirror-keep 2 "
        f"--auto-resume > {WORK}/train.log 2>&1 & echo egitim PID $!"
    )
    print(sh(train))

# --- checkpoint senkronu (10 dk'da bir HF'ye) ------------------------------
sync_running = out("pgrep -f '[v]m_ckpt_sync' || true")
if sync_running:
    print("[hucre] senkron zaten calisiyor, PID:", sync_running)
else:
    os.environ.update(CKPT_REPO="alztrk/bozkurt-50m-pretrain",
                      MIRROR=f"{WORK}/mirror", WORK=WORK)
    sync = (f"cd /content/bozkurt && nohup {sys.executable} "
            f"scripts/colab_train/vm_ckpt_sync.py "
            f"> {WORK}/sync.log 2>&1 & echo senkron PID $!")
    print(sh(sync))

time.sleep(25)
print("[hucre] ilk eğitim logları (son 60 satır):")
sh(f"tail -n 60 {WORK}/train.log")
print("[hucre] canli izleme: ayrı hücrede `!tail -f /content/work/train.log` "
      "veya vm_status.py")
