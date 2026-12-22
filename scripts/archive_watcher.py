"""HF aynasindaki checkpointleri politika ile Drive'a arsivler ve HF'yi budar.

Politika (varsayilan, --periodic/--milestone/--keep-hf ile degisir):
  - her 10K adimda bir: agirlik-only safetensors (optimizer durumu yok, ~0,6 GB)
  - her 100K adimda bir: tam .pt (devam edilebilir, ~1,8 GB)
  - digerleri: arsivlenmez; yalnizca "silinebilir" isaretcisi yazilir
  - HF'de her zaman en yeni --keep-hf checkpoint kalir

Guvenlik: bir checkpoint HF'den ancak Drive kopyasi tamamlandiktan VE
`archived/<ad>.done` isaretcisi yazildiktan sonra silinir. Isaretci icerigi
ya Drive hedefini ya da neden atlandigini soyler. Final checkpoint icin:
kosu bitince ayni komutu --final <adim> ile calistir (tam .pt arsivlenir).

Kullanim:
    python scripts/archive_watcher.py --dest "G:/Drive'im/projects/bozkurt/150m"
    python scripts/archive_watcher.py --dest ... --once
"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def step_of(name: str) -> int:
    match = re.search(r"step(\d+)", name)
    return int(match.group(1)) if match else -1


def decide(step: int, periodic: int, milestone: int, final: int) -> str:
    """Bu checkpoint nasil arsivlenmeli: full / weights / skip."""
    if step < 0:
        return "skip"
    if step == final or (milestone > 0 and step % milestone == 0):
        return "full"
    if periodic > 0 and step % periodic == 0:
        return "weights"
    return "skip"


def prunable(files: list[str], keep: int) -> list[str]:
    """En yeni keep disinda kalan checkpoint yollari (isaretci kontrolu cagirana ait)."""
    ckpts = sorted((f for f in files
                    if f.startswith("mirror/") and f.endswith(".pt")),
                   key=step_of)
    return ckpts[:-keep] if keep > 0 else ckpts


def write_marker(api: HfApi, repo: str, staging: Path, name: str,
                 content: str) -> None:
    staging.mkdir(parents=True, exist_ok=True)
    local = staging / "marker.txt"
    local.write_text(content + "\n")
    api.upload_file(path_or_fileobj=str(local),
                    path_in_repo=f"archived/{Path(name).name}.done",
                    repo_id=repo, repo_type="dataset",
                    commit_message=f"arsiv isaretcisi: {Path(name).name}")


def process_one(api: HfApi, repo: str, dest: Path, staging: Path, name: str,
                mode: str) -> str:
    """Tek checkpoint: Drive'a kopyala + isaretci yaz. Isaretci icerigini doner."""
    if mode == "skip":
        content = "skip: arsiv politikasi disinda"
        write_marker(api, repo, staging, name, content)
        return content
    local = Path(hf_hub_download(repo, name, repo_type="dataset",
                                local_dir=str(staging)))
    if mode == "full":
        target = dest / "full" / Path(name).name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.stat().st_size != local.stat().st_size:
            shutil.copy2(local, target)
        expected = local.stat().st_size
    else:
        target = dest / "weights" / (Path(name).stem + ".safetensors")
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable,
                        str(ROOT / "scripts/colab_train/export_inference.py"),
                        str(local), "--out", str(target)],
                       check=True, capture_output=True, text=True)
        expected = target.stat().st_size
    if not target.exists() or target.stat().st_size != expected:
        raise RuntimeError(f"kopya dogrulanamadi: {target}")
    local.unlink(missing_ok=True)
    content = f"drive:{target}"
    write_marker(api, repo, staging, name, content)
    return content


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default="alztrk/bozkurt-150m-pretrain")
    parser.add_argument("--dest", type=Path, required=True,
                        help="kalici arsiv koku (Drive)")
    parser.add_argument("--periodic", type=int, default=10_000,
                        help="bu adim araliginda agirlik-only arsivle (0: kapali)")
    parser.add_argument("--milestone", type=int, default=100_000,
                        help="bu adim araliginda tam .pt arsivle (0: kapali)")
    parser.add_argument("--keep-hf", type=int, default=4,
                        help="HF'de her zaman kalacak en yeni checkpoint sayisi")
    parser.add_argument("--final", type=int, default=-1,
                        help="final checkpoint adimi (tam .pt arsivlenir)")
    parser.add_argument("--poll-s", type=int, default=120)
    parser.add_argument("--staging", type=Path,
                        default=Path(r"C:\Users\agnes\AppData\Local\Temp\opencode\archive_watch"))
    parser.add_argument("--once", action="store_true",
                        help="tek tur calis ve cik (test icin)")
    args = parser.parse_args()

    api = HfApi()
    args.dest.mkdir(parents=True, exist_ok=True)
    while True:
        files = api.list_repo_files(args.repo, repo_type="dataset")
        markers = {f for f in files
                   if f.startswith("archived/") and f.endswith(".done")}
        ckpts = sorted((f for f in files
                        if f.startswith("mirror/") and f.endswith(".pt")),
                       key=step_of)
        for name in ckpts:
            marker = f"archived/{Path(name).name}.done"
            if marker in markers:
                continue
            mode = decide(step_of(name), args.periodic, args.milestone,
                          args.final)
            try:
                content = process_one(api, args.repo, args.dest, args.staging,
                                      name, mode)
                print(f"[arsiv] {name}: {content}", flush=True)
            except Exception as exc:  # ag hatasi -> sonraki turda tekrar
                print(f"[arsiv] hata: {name}: {type(exc).__name__}: {exc}"[:200],
                      flush=True)
        for path in prunable(files, args.keep_hf):
            marker = f"archived/{Path(path).name}.done"
            if marker not in markers:
                continue  # arsivlenmedi: silme
            try:
                api.delete_file(path, repo_id=args.repo, repo_type="dataset",
                                commit_message=f"budama: {Path(path).name} (arsivli)")
                print(f"[arsiv] budandi: {path}", flush=True)
            except Exception as exc:
                print(f"[arsiv] budama hatasi: {exc}"[:200], flush=True)
        if args.once:
            return 0
        time.sleep(args.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
