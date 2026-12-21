"""Colab web notebook'unda calistirilacak hucre (A100 vb. hazir oturum icin).

Kullanim:
  1. Colab'da soldaki anahtar simgesi -> Secrets -> HF_TOKEN adinda secret ekle
     (https://huggingface.co/settings/tokens - "write" yetkili token).
  2. Bu hucreyi notebook'a yapistir ve calistir.
  3. Egitim arka planda baslar; ilerlemek icin asagidaki STATUS hucrelerini
     kullanabilirsin (ya da CLI'dan vm_status.py).

Egitim oturum boyunca arka planda surer; checkpointler 10 dk'da bir HF
private repoya yazilir, oturum dusse bile kaldigi yerden devam eder.
"""
import os
import subprocess
import sys

from google.colab import userdata  # noqa: E402 - yalniz Colab'da var

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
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
