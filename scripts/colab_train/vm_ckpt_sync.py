"""Checkpoint aynasini periyodik olarak HF private repoya yukler.

Her yeni .pt dosyasi TEK TEK yuklenir (tum klasoru yeniden yuklemek yerine):
boylece bir dosya yuklendikten sonra VM dusse bile o checkpoint kaybolmaz ve
bant genisligi tekrar tekrar ayni dosyalara harcanmaz.
"""
import os
import time
from pathlib import Path

from huggingface_hub import HfApi

WORK = Path(os.environ["WORK"])
MIRROR = Path(os.environ["MIRROR"])
CKPT_REPO = os.environ["CKPT_REPO"]
TOKEN = os.environ["HF_TOKEN"]
INTERVAL = int(os.environ.get("SYNC_INTERVAL", "120"))
LEDGER = WORK / "sync_uploaded.txt"

api = HfApi(token=TOKEN)
api.create_repo(CKPT_REPO, repo_type="dataset", private=True, exist_ok=True)


def uploaded() -> set[str]:
    if not LEDGER.exists():
        return set()
    return set(LEDGER.read_text().split())


done = uploaded()
while not (WORK / "stop_sync").exists():
    if MIRROR.is_dir():
        for path in sorted(MIRROR.glob("*.pt")):
            key = f"{path.name}:{int(path.stat().st_mtime)}"
            if key in done:
                continue
            try:
                api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=f"mirror/{path.name}",
                    repo_id=CKPT_REPO,
                    repo_type="dataset",
                    commit_message=f"checkpoint {path.name}",
                )
                with open(LEDGER, "a") as handle:
                    handle.write(key + "\n")
                done.add(key)
                print(f"[sync] yuklendi {path.name} {time.strftime('%H:%M:%S')}",
                      flush=True)
            except Exception as exc:  # ag hatasi -> sonraki turda tekrar
                print(f"[sync] hata: {type(exc).__name__}: {exc}"[:200], flush=True)
    time.sleep(INTERVAL)
