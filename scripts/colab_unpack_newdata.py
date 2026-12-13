"""Colab A100: part2_* parcalarini birlestir, tar'i ac, paketi cozip data50m2 yap."""

import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")
TAR_PATH = Path("/content/50m2.packed.tar")
PACKED_DIR = Path("/content/50m.packed")
DATA_DIR = Path("/content/data50m2")


def main() -> int:
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    if not TAR_PATH.exists():
        parts = sorted(Path("/content").glob("part2_*"))
        print(f"parca sayisi: {len(parts)}", flush=True)
        with open(TAR_PATH, "wb") as out:
            for part in parts:
                out.write(part.read_bytes())
        print(f"tar birlestirildi: {TAR_PATH.stat().st_size} bayt", flush=True)
    # Eski packed/data dizinleri varsa temizle (yeni tar eskiyle karismasin).
    import shutil

    for stale in (PACKED_DIR, DATA_DIR):
        if stale.exists():
            shutil.rmtree(stale)
    with tarfile.open(TAR_PATH) as archive:
        archive.extractall("/content")
    if not DATA_DIR.exists():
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
    files = list(DATA_DIR.rglob("*.btok"))
    print(f"data50m2 hazir: {len(files)} shard", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
