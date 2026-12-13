"""Colab VM'inde benchmark matrisi kosar (zip yuklenmis olmali).

Kullanim (yerel terminalden):
    python -m zipfile -c bozkurt_test.zip src tests scripts
    colab new -s bench --gpu T4
    colab upload -s bench bozkurt_test.zip /content/bozkurt_test.zip
    colab exec -s bench -f scripts/colab_bench.py
    colab stop -s bench
"""

import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "src").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

    import torch

    from bozkurt.benchmark import run_benchmark

    print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    configs = [
        dict(sequence_length=2048, batch_size=8, compile_model=False),
        dict(sequence_length=2048, batch_size=8, compile_model=True),
        dict(sequence_length=1024, batch_size=8, compile_model=False),
        dict(sequence_length=1024, batch_size=16, compile_model=True),
        dict(sequence_length=4096, batch_size=4, compile_model=True),
    ]
    import gc

    for cfg in configs:
        try:
            result = run_benchmark(
                model_size="50m", steps=15, warmup=5, seed=41,
                device_name="cuda", **cfg,
            )
            print(cfg, "->", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in result.items()}, flush=True)
        except Exception as error:
            print(cfg, "HATA:", type(error).__name__, str(error)[:200], flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
