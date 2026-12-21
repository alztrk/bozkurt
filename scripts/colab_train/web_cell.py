"""Colab web notebook'unda calistirilacak hucre (A100 vb. hazir oturum icin).

Kullanim:
  1. Bu hucreyi notebook'a yapistir ve calistir.
  2. Istenen HF token'ini gir (https://huggingface.co/settings/tokens -
     "write" yetkili token; gizli sekilde okunur, notebook'a yazilmaz).
  3. Egitim arka planda baslar; ilerlemek icin asagidaki DURUM hucresini
     kullanabilirsin.

Egitim oturum boyunca arka planda surer; checkpointler 10 dk'da bir HF
private repoya yazilir, oturum dusse bile kaldigi yerden devam eder.
"""
import getpass
import os
import subprocess
import sys

TOKEN = getpass.getpass("HF_TOKEN (write yetkili): ").strip()
if not TOKEN:
    raise SystemExit("token gerekli")
os.environ["HF_TOKEN"] = TOKEN
os.environ["BOZKURT_SF_BUILD"] = "1"

ROOT = "/content/bozkurt"
if not os.path.isdir(ROOT):
    subprocess.run(
        ["git", "clone", "--depth", "1",
         "https://github.com/alztrk/bozkurt", ROOT], check=True)

subprocess.run(
    [sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"], check=True)

# --- DURUM HUCresi (ayri calistirilabilir) ---------------------------------
# subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_status.py"])

# --- CANLI IZLEME HUCresi (durdurmak icin huc bitirme dugmesi) ---------------
# import time
# while True:
#     print(subprocess.run(
#         ["tail", "-n", "20", "/content/work/train.log"],
#         capture_output=True, text=True).stdout)
#     time.sleep(30)
