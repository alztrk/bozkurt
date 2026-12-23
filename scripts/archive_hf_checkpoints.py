"""HF reposundaki eski checkpoint'leri yerel surucuye arsivleyip HF'den siler.

Her dosya icin: HF'den indir -> hedefe kopyala -> boyut dogrula -> HF'den sil.
Yalnizca en yeni --keep dosya HF'de kalir. Kopyalama dogrulanmadan silme yapilmaz.

Kullanim:
    python scripts/archive_hf_checkpoints.py \
        --repo alztrk/bozkurt-150m-pretrain --keep 2 \
        --dest "G:/Drive'im/bozkurt-ckpt-arsiv/150m"
"""
import argparse
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--keep", type=int, default=2,
                        help="HF'de kalacak en yeni dosya sayisi")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--staging", type=Path,
                        default=Path(r"C:\Users\agnes\AppData\Local\Temp\opencode\archive_staging"))
    args = parser.parse_args()

    api = HfApi()
    files = sorted(f for f in api.list_repo_files(args.repo, repo_type="dataset")
                   if f.endswith(".pt"))
    keep = set(files[-args.keep:]) if args.keep else set()
    todo = [f for f in files if f not in keep]
    print(f"{len(todo)} dosya arsivlenecek; HF'de kalacak: {sorted(keep)}",
          flush=True)
    args.dest.mkdir(parents=True, exist_ok=True)
    for name in todo:
        local = Path(hf_hub_download(args.repo, name, repo_type="dataset",
                                    local_dir=str(args.staging)))
        target = args.dest / Path(name).name
        if not target.exists() or target.stat().st_size != local.stat().st_size:
            shutil.copy2(local, target)
        if target.stat().st_size != local.stat().st_size:
            print(f"boyut uyusmuyor, silme YOK: {name}", flush=True)
            continue
        api.delete_file(name, repo_id=args.repo, repo_type="dataset",
                        commit_message=f"arsiv: {name} Drive'a kopyalandi")
        local.unlink(missing_ok=True)
        print(f"arsivlendi + silindi: {name}", flush=True)
    print("bitti", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
