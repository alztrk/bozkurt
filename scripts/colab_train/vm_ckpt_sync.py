"""Checkpoint aynasini periyodik olarak HF private repoya yukler."""
import os
import time
from pathlib import Path

from huggingface_hub import HfApi

WORK = Path(os.environ["WORK"])
MIRROR = Path(os.environ["MIRROR"])
CKPT_REPO = os.environ["CKPT_REPO"]
TOKEN = os.environ["HF_TOKEN"]
INTERVAL = int(os.environ.get("SYNC_INTERVAL", "600"))

api = HfApi(token=TOKEN)
api.create_repo(CKPT_REPO, repo_type="dataset", private=True, exist_ok=True)
last_upload = 0.0
while not (WORK / "stop_sync").exists():
    if MIRROR.is_dir() and any(MIRROR.glob("*.pt")):
        newest = max(p.stat().st_mtime for p in MIRROR.glob("*.pt"))
        if newest > last_upload:
            try:
                api.upload_folder(
                    repo_id=CKPT_REPO, repo_type="dataset",
                    folder_path=str(MIRROR), path_in_repo="mirror",
                    ignore_patterns=["*.tmp", "*.lock"],
                    commit_message="checkpoint sync")
                last_upload = newest
                print(f"[sync] yuklendi: {time.strftime('%H:%M:%S')}", flush=True)
            except Exception as exc:  # ag hatasi -> sonraki turda tekrar
                print(f"[sync] hata: {type(exc).__name__}: {exc}", flush=True)
    time.sleep(INTERVAL)
