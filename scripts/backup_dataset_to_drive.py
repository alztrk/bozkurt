"""V7 tokenize veri setini HF'den yerel Drive surucusune yedekler.

Her dosya: HF'den indir -> G: hedefine kopyala -> boyut dogrula -> yereli sil.
Yeniden calistirilabilir: hedefte ayni boyutta dosya varsa atlanir.

Kullanim:
    python scripts/backup_dataset_to_drive.py \
        --dest "G:/Drive'ım/projects/bozkurt/veri/tokenized_v7"
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "alztrk/bozkurt-v7-tokenized"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--staging", type=Path,
                        default=Path(r"C:\Users\agnes\AppData\Local\Temp\opencode\dataset_staging"))
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--prefix", default="",
                        help="yalnizca bu onekli yollar (bos: tum dosyalar)")
    parser.add_argument("--workers", type=int, default=8,
                        help="paralel indirme/kopyalama is parcacigi sayisi")
    args = parser.parse_args()

    api = HfApi()
    files = sorted(f for f in api.list_repo_files(args.repo, repo_type="dataset")
                   if f.startswith(args.prefix) and f != ".gitattributes")
    sizes = {e.path: getattr(e, "size", 0) or 0
             for e in api.list_repo_tree(args.repo, repo_type="dataset",
                                         recursive=True)
             if getattr(e, "path", "") in set(files)}
    print(f"{len(files)} dosya yedeklenecek", flush=True)

    def copy_one(name: str) -> bool:
        target = args.dest / name
        expected = sizes.get(name, 0)
        if target.exists() and expected and target.stat().st_size == expected:
            return True  # tam kopya zaten var
        if target.exists():
            target.unlink()  # yarim/eski kopya: bastan yaz
        local = Path(hf_hub_download(args.repo, name, repo_type="dataset",
                                    local_dir=str(args.staging)))
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with open(local, "rb") as src, open(target, "wb") as dst:
                    while chunk := src.read(1 << 24):
                        dst.write(chunk)
                break
            except OSError as exc:
                print(f"yazma hatasi (deneme {attempt + 1}): {name}: {exc}",
                      flush=True)
                if target.exists():
                    target.unlink()
                if attempt == 2:
                    return False
        if target.stat().st_size != local.stat().st_size:
            print(f"boyut uyusmuyor: {name}", flush=True)
            return False
        local.unlink(missing_ok=True)
        return True

    copied = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(copy_one, name): name for name in files}
        for i, future in enumerate(as_completed(futures), 1):
            if future.result():
                copied += 1
            if i % 500 == 0:
                print(f"{i}/{len(files)} tamam", flush=True)
    print(f"bitti: {copied}/{len(files)} dosya", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
