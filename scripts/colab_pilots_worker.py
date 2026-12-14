"""Colab A100 solo pilot kuyrugu: 6 kosu x 2000 adim (131M token), sirayla.

On kosul: guncel src /content/bozkurt_test altina yuklenmis, veri /content/data50m3.
Her kosu: seq2048 b32 lr3e-4 cosine warmup100 compile+Liger, seed 17.
Sonuclar /content/pilots/summary.jsonl + pilot-<ad>.metrics.jsonl dosyalarinda.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
DATA_DIR = Path("/content/data50m3")
OUT_DIR = Path("/content/pilots")
STEPS = 2000

PILOTS = [
    ("base", []),
    ("mtp", ["--mtp-depth", "1", "--mtp-weight", "0.3"]),
    ("normuon", ["--optimizer", "normuon", "--muon-lr", "0.002"]),
    ("pp-asym2", ["--ternary", "--quant-scheme", "asym2", "--ternary-plus"]),
    ("pp-sym15", ["--ternary", "--quant-scheme", "sym15", "--ternary-plus"]),
    ("asym2-anneal", ["--ternary", "--quant-scheme", "asym2",
                      "--quant-anneal-steps", str(STEPS)]),
]


def validations_of(ckpt: Path) -> list:
    metrics = ckpt.with_name(ckpt.stem + ".metrics.jsonl")
    rows = []
    if metrics.exists():
        for line in metrics.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") == "validation":
                rows.append((rec["step"], rec["validation_loss"]))
    return rows


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    summary_path = OUT_DIR / "summary.jsonl"
    for name, extra in PILOTS:
        ckpt = OUT_DIR / f"pilot-{name}.pt"
        record = {"pilot": name, "extra": extra}
        if ckpt.exists():
            record["skipped"] = True
            record["validations"] = validations_of(ckpt)
            print(f"ATLANDI (mevcut): {name}", flush=True)
        else:
            cmd = [
                sys.executable, "-m", "bozkurt.train",
                "--data", str(DATA_DIR),
                "--output", str(ckpt),
                "--model-size", "50m",
                "--steps", str(STEPS),
                "--batch-size", "32",
                "--sequence-length", "2048",
                "--learning-rate", "3e-4",
                "--warmup-steps", "100",
                "--compile",
                "--fused-ce",
                "--eval-interval", "500",
                "--checkpoint-interval", "100000",
                *extra,
            ]
            log_path = OUT_DIR / f"pilot-{name}.log"
            print(f"BASLIYOR: {name} {' '.join(extra)}", flush=True)
            t0 = time.time()
            with open(log_path, "ab") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                    env=env).returncode
            record["returncode"] = rc
            record["seconds"] = round(time.time() - t0, 1)
            record["validations"] = validations_of(ckpt)
            print(f"BITTI: {name} rc={rc} sure={record['seconds']}s "
                  f"validasyonlar={record['validations']}", flush=True)
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    print("PILOTLAR_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
