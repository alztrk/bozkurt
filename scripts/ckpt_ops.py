"""Checkpoint ve veri arsiv operasyonlari (birlesik giris noktasi).

archive     HF dataset reposundaki eski .pt dosyalarini Drive'a tasiyip siler;
            yalnizca en yeni --keep dosya HF'de kalir. Kopyalama dogrulanmadan silme yok.
watch       HF aynasini politika ile arsivler ve budar:
              - her 10K adimda bir: agirlik-only safetensors (~0,6 GB)
              - her 100K adimda bir: tam .pt (devam edilebilir)
              - HF'de her zaman en yeni --keep-hf checkpoint kalir; silme yalnizca
                archived/<ad>.done isaretcisi yazildiktan sonra yapilir.
pull-vm     VM aynasindan en yeni checkpoint'i yerele ceker, icerigini dogrular,
            politika ile arsivler (100K tam .pt, 10K agirlik-only) ve deftere yazar.
backup-data HF dataset reposundaki tokenize veriyi paralel olarak Drive'a yedekler.

Kullanim:
    python scripts/ckpt_ops.py archive --repo alztrk/bozkurt-150m-pretrain \
        --keep 2 --dest "G:/Drive'im/bozkurt-ckpt-arsiv/150m"
    python scripts/ckpt_ops.py watch --dest "G:/Drive'im/projects/bozkurt/150m" [--once]
    python scripts/ckpt_ops.py pull-vm [--session a100-web]
    python scripts/ckpt_ops.py backup-data --dest "G:/Drive'ım/projects/bozkurt/veri/tokenized_v7"
"""

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGING_DEFAULT = Path(r"C:\Users\agnes\AppData\Local\Temp\opencode\ckpt_ops_staging")


# ------------------------------------------------------------------ yardimcilar

def step_of(name: str) -> int:
    match = re.search(r"step(\d+)", name)
    return int(match.group(1)) if match else -1


def drive_root() -> Path:
    matches = sorted(Path("G:/").glob("Drive*"))
    if not matches:
        raise SystemExit("Drive surucusu bulunamadi")
    return matches[0]


def wsl(args: str, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", "-lc", args],
                          capture_output=True, text=True, timeout=timeout)


def export_weights(src: Path, target: Path) -> None:
    subprocess.run([sys.executable,
                    str(ROOT / "scripts/colab_train/export_inference.py"),
                    str(src), "--out", str(target)],
                   check=True, capture_output=True, text=True)


# --------------------------------------------------------------------- archive

def cmd_archive(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi, hf_hub_download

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


# ----------------------------------------------------------------------- watch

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
    """En yeni keep disinda kalan checkpoint yollari."""
    ckpts = sorted((f for f in files
                    if f.startswith("mirror/") and f.endswith(".pt")),
                   key=step_of)
    return ckpts[:-keep] if keep > 0 else ckpts


def write_marker(api, repo: str, staging: Path, name: str, content: str) -> None:
    staging.mkdir(parents=True, exist_ok=True)
    local = staging / "marker.txt"
    local.write_text(content + "\n")
    api.upload_file(path_or_fileobj=str(local),
                    path_in_repo=f"archived/{Path(name).name}.done",
                    repo_id=repo, repo_type="dataset",
                    commit_message=f"arsiv isaretcisi: {Path(name).name}")


def process_one(api, repo: str, dest: Path, staging: Path, name: str,
                mode: str) -> str:
    """Tek checkpoint: Drive'a kopyala + isaretci yaz. Isaretci icerigini doner."""
    if mode == "skip":
        content = "skip: arsiv politikasi disinda"
        write_marker(api, repo, staging, name, content)
        return content
    from huggingface_hub import hf_hub_download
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
        export_weights(local, target)
        expected = target.stat().st_size
    if not target.exists() or target.stat().st_size != expected:
        raise RuntimeError(f"kopya dogrulanamadi: {target}")
    local.unlink(missing_ok=True)
    content = f"drive:{target}"
    write_marker(api, repo, staging, name, content)
    return content


def cmd_watch(args: argparse.Namespace) -> int:
    from huggingface_hub import HfApi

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


# --------------------------------------------------------------------- pull-vm

def list_mirror(session: str) -> dict[int, str]:
    """VM aynasindaki tamamlanmis (sha256'si olan) checkpointler: step -> ad."""
    result = wsl(f"ls /content/work/mirror/*.pt.sha256 2>/dev/null | sed 's/.sha256$//'",
                 timeout=120)
    mirror: dict[int, str] = {}
    for line in (result.stdout or "").splitlines():
        name = Path(line.strip()).name
        if not name:
            continue
        mirror[step_of(name)] = name
    return mirror


def decide_pull(step: int, periodic: int, milestone: int, newest: bool) -> str:
    """En yeni checkpoint her zaman tam saklanir: VM aynasi dondurulmus bir
    pencere tutar ve oturum kapaninca hepsi kaybolur; en yenisi en degerlidir."""
    if newest or step < 0:
        return "full"
    if step % milestone == 0:
        return "full"
    if step % periodic == 0:
        return "weights"
    return "skip"


def cmd_pull_vm(args: argparse.Namespace) -> int:
    local_dir = ROOT / "checkpoints" / "150m"
    ledger = local_dir / "pulled.txt"
    local_dir.mkdir(parents=True, exist_ok=True)
    done = set(ledger.read_text().split()) if ledger.exists() else set()
    mirror = list_mirror(args.session)
    if not mirror:
        print("ayna bos ya da okunamadi")
        return 0

    for step, name in sorted(mirror.items()):
        key = name if step < 0 else str(step)
        if key in done:
            continue
        # sft dosyalari her zaman tam .pt olarak arsivlenir
        mode = "full" if "sft" in name else decide_pull(
            step, args.periodic, args.milestone, newest=(step == max(mirror)))
        if mode == "skip":
            print(f"step{step}: aralikta degil, atlandi")
            continue
        local = local_dir / name
        print(f"indiriliyor: {name}", flush=True)
        result = wsl(f"colab download -s {args.session} /content/work/mirror/{name} "
                     f"{local_dir.as_posix()}/{name}", timeout=1800)
        if result.returncode != 0 or not local.exists():
            print("indirme basarisiz:", (result.stdout + result.stderr)[-300:])
            continue
        import torch
        payload = torch.load(local, map_location="cpu", weights_only=True, mmap=True)
        if step >= 0 and int(payload.get("step", -1)) != step:
            print(f"DOGRULAMA BASARISIZ: dosya adi {step}, icerik {payload.get('step')}")
            local.unlink(missing_ok=True)
            continue
        del payload

        archive = drive_root() / "projects" / "bozkurt" / "150m"
        if mode == "full":
            target = archive / "full" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, target)
            print(f"tam .pt Drive'a: {target}")
        else:
            target = archive / "weights" / (local.stem + ".safetensors")
            target.parent.mkdir(parents=True, exist_ok=True)
            export_weights(local, target)
            print(f"agirlik-only Drive'a: {target}")
        local.unlink(missing_ok=True)
        done.add(key)
        with open(ledger, "a") as handle:
            handle.write(f"{key}\n")
    return 0


# ----------------------------------------------------------------- backup-data

def cmd_backup_data(args: argparse.Namespace) -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from huggingface_hub import HfApi, hf_hub_download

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


# ------------------------------------------------------------------------ main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("archive", help="HF'daki eski .pt'leri Drive'a tasi + HF'den sil")
    p.add_argument("--repo", required=True)
    p.add_argument("--keep", type=int, default=2,
                   help="HF'de kalacak en yeni dosya sayisi")
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--staging", type=Path, default=STAGING_DEFAULT)
    p.set_defaults(func=cmd_archive)

    p = sub.add_parser("watch", help="HF aynasini politika ile arsivle + budama")
    p.add_argument("--repo", default="alztrk/bozkurt-150m-pretrain")
    p.add_argument("--dest", type=Path, required=True,
                   help="kalici arsiv koku (Drive)")
    p.add_argument("--periodic", type=int, default=10_000,
                   help="bu adim araliginda agirlik-only arsivle (0: kapali)")
    p.add_argument("--milestone", type=int, default=100_000,
                   help="bu adim araliginda tam .pt arsivle (0: kapali)")
    p.add_argument("--keep-hf", type=int, default=4,
                   help="HF'de her zaman kalacak en yeni checkpoint sayisi")
    p.add_argument("--final", type=int, default=-1,
                   help="final checkpoint adimi (tam .pt arsivlenir)")
    p.add_argument("--poll-s", type=int, default=120)
    p.add_argument("--staging", type=Path, default=STAGING_DEFAULT)
    p.add_argument("--once", action="store_true",
                   help="tek tur calis ve cik (test icin)")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("pull-vm", help="VM aynasindan checkpoint cek + arsivle")
    p.add_argument("--session", default="a100-web")
    p.add_argument("--periodic", type=int, default=10_000)
    p.add_argument("--milestone", type=int, default=100_000)
    p.set_defaults(func=cmd_pull_vm)

    p = sub.add_parser("backup-data", help="HF tokenize veriyi Drive'a yedekle")
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--staging", type=Path, default=STAGING_DEFAULT)
    p.add_argument("--repo", default="alztrk/bozkurt-v7-tokenized")
    p.add_argument("--prefix", default="",
                   help="yalnizca bu onekli yollar (bos: tum dosyalar)")
    p.add_argument("--workers", type=int, default=8,
                   help="paralel indirme/kopyalama is parcacigi sayisi")
    p.set_defaults(func=cmd_backup_data)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())