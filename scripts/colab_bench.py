"""Colab VM'inde benchmark matrisi kosar (her ayar ayri surecte).

Kullanim (yerel terminalden):
    python -m zipfile -c bozkurt_test.zip src tests scripts
    colab new -s bench --gpu L4
    colab upload -s bench bozkurt_test.zip /content/bozkurt_test.zip
    colab exec -s bench --timeout 1800 -f scripts/colab_bench.py
    colab stop -s bench
"""

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")

CONFIGS = [
    dict(sequence_length=1024, batch_size=16, compile_model=True),
    dict(sequence_length=1024, batch_size=16, compile_model=True, compile_mode="reduce-overhead"),
    dict(sequence_length=1024, batch_size=12, compile_model=True),
    dict(sequence_length=1536, batch_size=16, compile_model=True),
    dict(sequence_length=2048, batch_size=12, compile_model=True),
]

RUNNER = """
import json, sys
sys.path.insert(0, "/content/bozkurt_test/src")
sys.path.insert(0, "/content/bozkurt_test")
from bozkurt.benchmark import run_benchmark
cfg = json.loads(sys.argv[1])
result = run_benchmark(model_size="50m", steps=20, warmup=10, seed=41, device_name="cuda", **cfg)
print("RESULT_JSON:" + json.dumps(result))
"""


def main() -> int:
    if ZIP_PATH.exists() and not (ROOT / "src").exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)

    import torch

    print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush=True)
    for cfg in CONFIGS:
        proc = subprocess.run(
            [sys.executable, "-c", RUNNER, __import__("json").dumps(cfg)],
            capture_output=True,
            text=True,
        )
        result_line = next(
            (line for line in proc.stdout.splitlines() if line.startswith("RESULT_JSON:")),
            "",
        )
        if result_line:
            print(cfg, "->", result_line[len("RESULT_JSON:"):], flush=True)
        else:
            tail = (proc.stderr.strip().splitlines() or ["?"])[-1]
            print(cfg, "HATA:", tail[:220], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
