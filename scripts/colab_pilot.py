"""Colab A100'de 50M pilot kosu: veriyi ac, 2000 adim egit, ornek uret.

On kosul: bozkurt_test.zip (kod + vocab) ve 50m.packed.tar oturuma yuklenmis.
Kullanim:
    colab exec -s bench-a100 --timeout 3600 -f scripts/colab_pilot.py
"""

import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
CODE_ZIP = Path("/content/bozkurt_test.zip")
DATA_TAR = Path("/content/50m.packed.tar")
PACKED_DIR = Path("/content/50m.packed")
DATA_DIR = Path("/content/data50m")
CKPT = Path("/content/checkpoints/pilot-50m.pt")
VOCAB = Path("/content/tokenizer_16k_v2.vocab")


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, text=True, **kwargs)


def main() -> int:
    if CODE_ZIP.exists():
        with zipfile.ZipFile(CODE_ZIP) as archive:
            archive.extractall(ROOT)
    if not VOCAB.exists():
        raise SystemExit(f"vocab yok: {VOCAB}")
    if not DATA_TAR.exists():
        parts = sorted(Path("/content").glob("part_*"))
        if parts:
            with open(DATA_TAR, "wb") as out:
                for part in parts:
                    out.write(part.read_bytes())
            print(f"tar birlestirildi: {len(parts)} parca, {DATA_TAR.stat().st_size} bayt", flush=True)
    if not DATA_DIR.exists():
        if not PACKED_DIR.exists():
            with tarfile.open(DATA_TAR) as archive:
                archive.extractall("/content")
        env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
        run(
            [sys.executable, str(ROOT / "scripts/unpack_dataset.py"),
             str(PACKED_DIR), "--output", str(DATA_DIR)],
            env=env,
        )
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    run(
        [
            sys.executable, "-m", "bozkurt.train",
            "--data", str(DATA_DIR),
            "--output", str(CKPT),
            "--model-size", "50m",
            "--steps", "2000",
            "--batch-size", "32",
            "--sequence-length", "2048",
            "--learning-rate", "3e-4",
            "--warmup-steps", "100",
            "--compile",
            "--fused-ce",
            "--eval-interval", "500",
            "--checkpoint-interval", "500",
        ],
        env=env,
    )
    metrics = CKPT.with_suffix(".metrics.jsonl")
    if metrics.exists():
        lines = metrics.read_text(encoding="utf-8").splitlines()
        print("--- metrics (ilk/son) ---", flush=True)
        for line in lines[:2] + lines[-3:]:
            print(line, flush=True)
    for prompt in ("Türkiye'nin başkenti", "The capital of France is"):
        proc = subprocess.run(
            [
                sys.executable, "-m", "bozkurt.sample", str(CKPT), prompt,
                "--vocab", str(VOCAB), "--max-new-tokens", "32", "--seed", "0",
            ],
            capture_output=True, text=True, env=env,
        )
        print(f"--- ornek [{prompt}] exit={proc.returncode} ---", flush=True)
        print(proc.stdout.strip()[:2000], flush=True)
        if proc.returncode:
            print(proc.stderr.strip().splitlines()[-1][:500], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
