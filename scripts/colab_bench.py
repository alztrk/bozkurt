"""Tek kanonik Colab benchmarki (gercek egitim yolu: derlenmis govde+Liger).

Varsayilan profil: base FP, seq2048, b32, 60 olcum adimi, 1 tekrar.
Ortam degiskenleriyle:
  BENCH_ARCH=base|hlt|hybrid, BENCH_SEQ, BENCH_BATCH, BENCH_STEPS,
  BENCH_WARMUP, BENCH_REPEATS, BENCH_TERNARY=1, BENCH_QUANT_SCHEME,
  BENCH_MATRIX=sweep (arch x seq x batch izgara), BENCH_PROFILE=1 (profiler)

Kullanim:
    colab exec -s bench-a100 --timeout 1800 -f scripts/colab_bench.py
"""

import os
import statistics
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
ZIP_PATH = Path("/content/bozkurt_test.zip")

RUNNER = """
import json, sys
sys.path.insert(0, "/content/bozkurt_test/src")
sys.path.insert(0, "/content/bozkurt_test")
from bozkurt.benchmark import run_benchmark
cfg = json.loads(sys.argv[1])
result = run_benchmark(steps=cfg.pop("steps"), warmup=cfg.pop("warmup"),
                       seed=41, device_name="cuda", **cfg)
print("RESULT_JSON:" + json.dumps(result))
if "profile_table" in result:
    print(result["profile_table"])
"""


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def configs() -> list[dict]:
    base = dict(
        model_size="50m",
        arch=os.environ.get("BENCH_ARCH", "base"),
        sequence_length=_env_int("BENCH_SEQ", 2048),
        batch_size=_env_int("BENCH_BATCH", 32),
        ternary=os.environ.get("BENCH_TERNARY", "") == "1",
        quant_scheme=os.environ.get("BENCH_QUANT_SCHEME", "ternary"),
        compile_model=True,
        use_liger=True,
        profile=os.environ.get("BENCH_PROFILE", "") == "1",
    )
    # Kisa olcum varsayilani: 30 adim/10 isinma, 60 adimla fark < %1 (14 Ara olcumu).
    # Kesin karar gereken adaylarda BENCH_STEPS=120 + BENCH_REPEATS=3 ile tekrar.
    steps = _env_int("BENCH_STEPS", 30)
    warmup = _env_int("BENCH_WARMUP", 10)
    if os.environ.get("BENCH_MATRIX", "") == "sweep":
        out = []
        for arch, seq, batch in (
            ("base", 2048, 32), ("base", 4096, 16),
            ("hlt", 2048, 32), ("hlt", 4096, 16), ("hybrid", 2048, 32),
        ):
            cfg = dict(base, arch=arch, sequence_length=seq, batch_size=batch)
            out.append(dict(cfg, steps=steps, warmup=warmup))
        return out
    return [dict(base, steps=steps, warmup=warmup)]


def main() -> int:
    if ZIP_PATH.exists():
        with zipfile.ZipFile(ZIP_PATH) as archive:
            archive.extractall(ROOT)
    import torch

    print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush=True)
    repeats = _env_int("BENCH_REPEATS", 1)
    for cfg in configs():
        speeds = []
        for rep in range(repeats):
            proc = subprocess.run(
                [sys.executable, "-c", RUNNER, __import__("json").dumps(cfg)],
                capture_output=True, text=True,
            )
            line = next(
                (item for item in proc.stdout.splitlines() if item.startswith("RESULT_JSON:")),
                "",
            )
            if not line:
                tail = (proc.stderr.strip().splitlines() or ["?"])[-1]
                print(cfg, "HATA:", tail[:300], flush=True)
                continue
            result = __import__("json").loads(line[len("RESULT_JSON:"):])
            speeds.append(result["tokens_per_second"])
            print(cfg, f"tekrar{rep}", "->", line[len("RESULT_JSON:"):], flush=True)
            table_start = proc.stdout.find("CUDA time")
            if cfg.get("profile") and "profile_table" in result:
                print(result["profile_table"], flush=True)
        if speeds:
            print("OZET", cfg.get("arch"), cfg.get("sequence_length"), cfg.get("batch_size"),
                  "medyan tok/sn:", round(statistics.median(speeds)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
