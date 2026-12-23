"""VM aynasindan en yeni checkpoint'i yerele ceker ve politikaya gore arsivler.

HF aynasi yerine dogrudan VM'den cekim (HF depolama kotasi sorunlari nedeniyle):
  1. VM aynasini listeler (sha256'si olan = tamamlanmis dosyalar)
  2. En yeni tamamlanmis checkpoint'i indirir ve icerigini dogrular
  3. Politika:
     - 100K kati -> tam .pt hem yerelde hem Drive'da saklanir
     - 10K kati  -> agirlik-only safetensors Drive'a, yerel .pt silinir
     - digerleri -> yalnizca kaydedilir, yerel .pt silinir (yer tasarrufu)
  4. Islenenler checkpoints/150m/pulled.txt defterine yazilir.

Kullanim:
    python scripts/pull_checkpoint_from_vm.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "checkpoints" / "150m"
LEDGER = LOCAL / "pulled.txt"


def wsl(args: str, timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(["wsl", "-d", "Ubuntu", "--", "bash", "-lc", args],
                          capture_output=True, text=True, timeout=timeout)


def drive_root() -> Path:
    matches = sorted(Path("G:/").glob("Drive*"))
    if not matches:
        raise SystemExit("Drive surucusu bulunamadi")
    return matches[0]


def list_mirror(session: str) -> dict[int, str]:
    """{adim: dosya adi} - yalnizca sha256'si olan (tamamlanmis) .pt'ler."""
    result = wsl(f"colab ls -s {session} /content/work/mirror")
    names = [line.strip() for line in result.stdout.splitlines()
             if line.strip().startswith("150m") or line.strip().startswith("mirror")]
    names = [Path(n).name for n in names]
    completed = {}
    for name in names:
        if not name.endswith(".pt"):
            continue
        if f"{name}.sha256" not in names:
            continue
        try:
            step = int(name.split("step")[-1].split(".")[0])
        except ValueError:
            continue
        completed[step] = name
    return completed


def decide(step: int, periodic: int, milestone: int, newest: bool = False) -> str:
    """Politika: 'full' (100K kati ya da en yeni), 'weights' (10K kati) veya 'skip'.

    En yeni checkpoint her zaman tam saklanir: VM aynasi dondurulmus bir pencere
    tutar ve oturum kapaninca hepsi kaybolur; en yenisi ise en degerli olandir.
    """
    if newest or step < 0:
        return "full"
    if step % milestone == 0:
        return "full"
    if step % periodic == 0:
        return "weights"
    return "skip"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", default="a100-web")
    parser.add_argument("--periodic", type=int, default=10_000)
    parser.add_argument("--milestone", type=int, default=100_000)
    args = parser.parse_args()

    LOCAL.mkdir(parents=True, exist_ok=True)
    done = set(LEDGER.read_text().split()) if LEDGER.exists() else set()
    mirror = list_mirror(args.session)
    if not mirror:
        print("ayna bos ya da okunamadi")
        return 0

    for step, name in sorted(mirror.items()):
        key = name if step < 0 else str(step)
        if key in done:
            continue
        # sft dosyalari her zaman tam .pt olarak arsivlenir
        mode = "full" if "sft" in name else decide(
            step, args.periodic, args.milestone, newest=(step == max(mirror)))
        if mode == "skip":
            print(f"step{step}: aralikta degil, atlandi")
            continue
        local = LOCAL / name
        print(f"indiriliyor: {name}", flush=True)
        result = wsl(f"colab download -s {args.session} /content/work/mirror/{name} "
                     f"/mnt/d/projects/bozkurt/checkpoints/150m/{name}", timeout=1800)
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

        drive = drive_root()
        archive = drive / "projects" / "bozkurt" / "150m"
        if mode == "full":
            target = archive / "full" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy2(local, target)
            print(f"tam .pt Drive'a: {target}")
        else:  # weights
            target = archive / "weights" / (local.stem + ".safetensors")
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable,
                            str(ROOT / "scripts/colab_train/export_inference.py"),
                            str(local), "--out", str(target)],
                           check=True, capture_output=True, text=True)
            print(f"agirlik-only Drive'a: {target}")
        local.unlink(missing_ok=True)
        done.add(key)
        with open(LEDGER, "a") as handle:
            handle.write(f"{key}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
