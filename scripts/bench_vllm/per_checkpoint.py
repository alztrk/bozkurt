"""Her yeni checkpoint'te vLLM benchmarkini kosar (WSL vLLM venv'inde).

Akis (checkpoint basina):
  HF'den indir -> export_inference (safetensors) -> prepare_model (HF dizin)
  -> serve.sh -> run_bench.py -> stop.sh -> buyuk dosyalari sil

Kullanim (WSL icinde):
    ~/venvs/vllm/bin/python scripts/bench_vllm/per_checkpoint.py
    ~/venvs/vllm/bin/python scripts/bench_vllm/per_checkpoint.py \
        --repo alztrk/bozkurt-150m-pretrain --tag-prefix 150m \
        --work checkpoints/bench_vllm/150m --out runs/bench_vllm/150m
Durdurma: /tmp/stop_per_ckpt dosyasi olustur ya da --max-hours dolsun.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_REPO = Path("/mnt/d/projects/bozkurt")
STOP_FILE = Path("/tmp/stop_per_ckpt")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def list_checkpoints(repo: str) -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.endswith(".pt") and "-step" in f)


def processed(state: Path) -> set[str]:
    return set(state.read_text().split()) if state.exists() else set()


def run_step(name: str, repo: str, tag_prefix: str, work: Path, out: Path,
             env: dict) -> None:
    step = name.split("step")[-1].split(".")[0]
    tag = f"{tag_prefix}-step{step}"
    from huggingface_hub import hf_hub_download

    log(f"{tag}: indiriliyor")
    pt = Path(hf_hub_download(repo, name, repo_type="dataset",
                             local_dir=str(work / "incoming")))
    st = work / "incoming" / f"{tag}.safetensors"
    hf_dir = work / f"{tag}-hf"
    log(f"{tag}: safetensors + HF dizin")
    subprocess.run([sys.executable, str(DEFAULT_REPO / "scripts/colab_train/export_inference.py"),
                    str(pt), "--out", str(st)], env=env, check=True,
                   capture_output=True, text=True)
    subprocess.run([sys.executable, str(DEFAULT_REPO / "scripts/bench_vllm/prepare_model.py"),
                    "--checkpoint", str(st), "--out", str(hf_dir)], env=env,
                   check=True, capture_output=True, text=True)
    log(f"{tag}: vLLM serve")
    try:
        subprocess.run(["bash", str(DEFAULT_REPO / "scripts/bench_vllm/serve.sh")],
                       env=dict(env, MODEL_DIR=str(hf_dir)), check=True,
                       capture_output=True, text=True, timeout=600)
        log(f"{tag}: benchmark")
        subprocess.run([sys.executable, str(DEFAULT_REPO / "scripts/bench_vllm/run_bench.py"),
                        "--checkpoint", str(st), "--out", str(out / tag),
                        "--vocab", str(DEFAULT_REPO / "data/v6_tokenizer/final_bpe_16k.vocab")],
                       env=env, check=True, capture_output=True, text=True,
                       timeout=3600)
        log(f"{tag}: tamam")
    finally:
        subprocess.run(["bash", str(DEFAULT_REPO / "scripts/bench_vllm/stop.sh")],
                       check=False, capture_output=True, text=True)
        for path in (pt, st):
            Path(path).unlink(missing_ok=True)
        if hf_dir.is_dir():
            import shutil
            shutil.rmtree(hf_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default="alztrk/bozkurt-50m-mid-v2")
    parser.add_argument("--tag-prefix", default="mid")
    parser.add_argument("--work", type=Path,
                        default=DEFAULT_REPO / "checkpoints/bench_vllm")
    parser.add_argument("--out", type=Path, default=DEFAULT_REPO / "runs/bench_vllm")
    parser.add_argument("--max-hours", type=float, default=6.0)
    parser.add_argument("--poll-s", type=int, default=120)
    args = parser.parse_args()

    work, out = args.work, args.out
    state = work / "processed.txt"
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(DEFAULT_REPO / "src"))

    deadline = time.time() + args.max_hours * 3600
    while time.time() < deadline and not STOP_FILE.exists():
        try:
            done = processed(state)
            pending = [n for n in list_checkpoints(args.repo) if n not in done]
        except Exception as exc:  # noqa: BLE001
            log(f"repo listelenemedi: {type(exc).__name__}: {exc}"[:160])
            pending = []
        for name in pending:
            if STOP_FILE.exists():
                break
            try:
                run_step(name, args.repo, args.tag_prefix, work, out, env)
                with open(state, "a") as handle:
                    handle.write(name + "\n")
            except Exception as exc:  # noqa: BLE001
                log(f"{name} HATA: {type(exc).__name__}: {exc}"[:200])
        time.sleep(args.poll_s)
    log("dongu bitti")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
