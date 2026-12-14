"""Colab A100: cubic-NS saglamasi + cubic pilotu + WD=1.0 pilotu (2000 adim esit).

Referans (quintic normuon pilotu): validation 3.1270, sure 489.6s.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/content/bozkurt_test")
DATA_DIR = Path("/content/data50m3")
OUT_DIR = Path("/content/pilots2")
STEPS = 2000


def ns_sanity() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from bozkurt.optimizer import _ns5, _ns_cubic

    torch.manual_seed(0)
    for shape in [(64, 128), (128, 64), (96, 96)]:
        x = torch.randn(shape)
        polar = torch.linalg.svd(x, full_matrices=False)
        u, vh = polar.U, polar.Vh
        target = u @ vh
        for name, fn in (("quintic", _ns5), ("cubic", _ns_cubic)):
            out = fn(x.clone())
            err = float((out - target).norm() / target.norm())
            sv = torch.linalg.svdvals(out.float())
            print(f"NS {name} {shape}: polar hata={err:.4f} "
                  f"sv[min={float(sv.min()):.3f} max={float(sv.max()):.3f}]", flush=True)
    if torch.cuda.is_available():
        for shape in [(512, 1408), (1408, 512)]:
            x = torch.randn(shape, device="cuda", dtype=torch.float32)
            for name, fn in (("quintic", _ns5), ("cubic", _ns_cubic)):
                for _ in range(3):
                    fn(x)
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(20):
                    fn(x)
                torch.cuda.synchronize()
                print(f"NS sure {name} {shape}: {(time.time()-t0)/20*1000:.2f} ms/cagri", flush=True)


def validations_of(ckpt: Path) -> list:
    metrics = ckpt.with_name(ckpt.stem + ".metrics.jsonl")
    rows = []
    if metrics.exists():
        for line in metrics.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") == "validation":
                rows.append((rec["step"], round(rec["validation_loss"], 4)))
    return rows


def run_pilot(name: str, extra: list, env: dict) -> None:
    ckpt = OUT_DIR / f"pilot-{name}.pt"
    cmd = [
        sys.executable, "-m", "bozkurt.train",
        "--data", str(DATA_DIR), "--output", str(ckpt),
        "--model-size", "50m", "--steps", str(STEPS),
        "--batch-size", "32", "--sequence-length", "2048",
        "--learning-rate", "3e-4", "--warmup-steps", "100",
        "--compile", "--fused-ce",
        "--eval-interval", "500", "--checkpoint-interval", "100000",
        *extra,
    ]
    print(f"BASLIYOR: {name} {' '.join(extra)}", flush=True)
    t0 = time.time()
    log_path = OUT_DIR / f"pilot-{name}.log"
    with open(log_path, "ab") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    print(f"BITTI: {name} rc={rc} sure={time.time()-t0:.1f}s "
          f"validasyonlar={validations_of(ckpt)}", flush=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run([sys.executable, "-c", "import liger_kernel"], capture_output=True)
    if probe.returncode:
        print("liger-kernel kuruluyor...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "liger-kernel"], check=True)
    ns_sanity()
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    run_pilot("cubic", ["--optimizer", "normuon", "--muon-lr", "0.002",
                        "--muon-ns", "cubic"], env)
    run_pilot("wd1", ["--optimizer", "normuon", "--muon-lr", "0.002",
                      "--weight-decay", "1.0"], env)
    print("PILOTLAR2_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
