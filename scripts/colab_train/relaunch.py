"""VM'de repoyu guncelleyip egitimi (yeniden) baslatir."""
import subprocess
import sys

ROOT = "/content/bozkurt"
subprocess.run(["git", "-C", ROOT, "pull", "--ff-only"], check=False)
subprocess.run([sys.executable, f"{ROOT}/scripts/colab_train/vm_setup.py"],
               check=True)
