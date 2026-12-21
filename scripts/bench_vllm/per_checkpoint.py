"""Her yeni mid checkpoint'inde vLLM benchmarkini kosar (WSL vLLM venv'inde).

Akis (checkpoint basina):
  HF'den indir -> export_inference (safetensors) -> prepare_model (HF dizin)
  -> serve.sh -> run_bench.py -> stop.sh -> buyuk dosyalari sil

Kullanim (WSL icinde):
    ~/venvs/vllm/bin/python scripts/bench_vllm/per_checkpoint.py
Durdurma: /tmp/stop_per_ckpt dosyasi olustur ya da MAX_HOURS dolsun.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/mnt/d/projects/bozkurt")
CKPT_REPO = "alztrk/bozkurt-50m-mid-v2"
WORK = REPO / "checkpoints/bench_vllm"
OUT = REPO / "runs/bench_vllm"
STATE = WORK / "processed.txt"
MAX_HOURS = float(os.environ.get("MAX_HOURS", "6"))
POLL_S = int(os.environ.get("POLL_S", "120"))

ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"))
STOP_FILE = Path("/tmp/stop_per_ckpt")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def list_checkpoints() -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(CKPT_REPO, repo_type="dataset")
    return sorted(f for f in files if f.endswith(".pt") and "-step" in f)


def processed() -> set[str]:
    return set(STATE.read_text().split()) if STATE.exists() else set()


def run_step(name: str) -> None:
    step = name.split("step")[-1].split(".")[0]
    tag = f"mid-step{step}"
    from huggingface_hub import hf_hub_download

    log(f"{tag}: indiriliyor")
    pt = Path(hf_hub_download(CKPT_REPO, name, repo_type="dataset",
                             local_dir=str(WORK / "incoming")))
    st = WORK / "incoming" / f"{tag}.safetensors"
    hf_dir = WORK / f"{tag}-hf"
    log(f"{tag}: safetensors + HF dizin")
    subprocess.run([sys.executable, str(REPO / "scripts/colab_train/export_inference.py"),
                    str(pt), "--out", str(st)], env=ENV, check=True,
                   capture_output=True, text=True)
    subprocess.run([sys.executable, str(REPO / "scripts/bench_vllm/prepare_model.py"),
                    "--checkpoint", str(st), "--out", str(hf_dir)], env=ENV,
                   check=True, capture_output=True, text=True)
    log(f"{tag}: vLLM serve")
    try:
        subprocess.run(["bash", str(REPO / "scripts/bench_vllm/serve.sh")],
                       env=dict(ENV, MODEL_DIR=str(hf_dir)), check=True,
                       capture_output=True, text=True, timeout=600)
        log(f"{tag}: benchmark")
        subprocess.run([sys.executable, str(REPO / "scripts/bench_vllm/run_bench.py"),
                        "--checkpoint", str(st), "--out", str(OUT / tag),
                        "--vocab", str(REPO / "data/v6_tokenizer/final_bpe_16k.vocab")],
                       env=ENV, check=True, capture_output=True, text=True,
                       timeout=3600)
        log(f"{tag}: tamam")
    finally:
        subprocess.run(["bash", str(REPO / "scripts/bench_vllm/stop.sh")],
                       check=False, capture_output=True, text=True)
        for path in (pt, st):
            Path(path).unlink(missing_ok=True)
    with open(STATE, "a") as handle:
        handle.write(name + "\n")


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + MAX_HOURS * 3600
    while time.time() < deadline and not STOP_FILE.exists():
        try:
            pending = [n for n in list_checkpoints() if n not in processed()]
        except Exception as exc:  # noqa: BLE001
            log(f"repo listelenemedi: {type(exc).__name__}: {exc}"[:160])
            pending = []
        for name in pending:
            if STOP_FILE.exists():
                break
            try:
                run_step(name)
            except Exception as exc:  # noqa: BLE001
                log(f"{name} HATA: {type(exc).__name__}: {exc}"[:200])
        time.sleep(POLL_S)
    log("dongu bitti")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
