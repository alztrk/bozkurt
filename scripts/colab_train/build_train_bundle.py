"""Egitim icin Colab paketini olusturur (kod + native kaynak + sozluk)."""
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get(
    "BUNDLE_OUT",
    r"C:\Users\agnes\AppData\Local\Temp\opencode\colab_train_bundle.zip"))

FILES = []
FILES += [p for p in (ROOT / "src").rglob("*.py") if "__pycache__" not in p.parts]
FILES.append(ROOT / "pyproject.toml")
FILES += [p for p in (ROOT / "native/cuda/schedulefree").glob("sf_adamw.*")]
FILES.append(ROOT / "native/cuda/schedulefree/sf_ops.py")
FILES += [p for p in (ROOT / "native/cuda/engine").glob("*.py") if "__pycache__" not in p.parts]
FILES.append(ROOT / "data/v6_tokenizer/final_bpe_16k.vocab")

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for path in FILES:
        z.write(path, path.relative_to(ROOT).as_posix())

print(f"{OUT}: {len(FILES)} dosya, {OUT.stat().st_size / 1e6:.1f} MB")
