"""Colab A100: HF Hub'daki paketlenmis alt kumeyi indirip acip data50m3 yapar.

On kosul: /content/hf_token dosyasi (kullanicinin HF tokeni, kucuk dosya yuklenmeli)
ve /content/bozkurt_test.zip guncel kod.
Repo: alztrk/bozkurt-50m-v3data (ozel). Indirilen .btok.zz agaci unpack_dataset
ile /content/data50m3 altina acilir.
"""

import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")
TOKEN_FILE = Path("/content/hf_token")
REPO = "alztrk/bozkurt-50m-v3data"
PACKED_DIR = Path("/content/50m.packed")
DATA_DIR = Path("/content/data50m3")


def main() -> int:
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    if DATA_DIR.exists():
        print(f"data zaten var: {DATA_DIR} ({len(list(DATA_DIR.rglob('*.btok')))} shard)", flush=True)
        return 0
    from huggingface_hub import snapshot_download

    token = TOKEN_FILE.read_text().strip() if TOKEN_FILE.exists() else None
    snapshot_download(
        repo_id=REPO, repo_type="dataset", local_dir=str(PACKED_DIR), token=token
    )
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/unpack_dataset.py"),
         str(PACKED_DIR), "--output", str(DATA_DIR)],
        env=env, text=True, capture_output=True,
    )
    print(proc.stdout[-1000:], flush=True)
    if proc.returncode:
        print(proc.stderr[-2000:], flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
