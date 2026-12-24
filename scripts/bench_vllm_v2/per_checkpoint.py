"""Her yeni veya yerel checkpoint'te vLLM v2 benchmarkini kosar (WSL vLLM venv'inde).

Iki kullanim modu:
  1. Tek yerel checkpoint modu (orn. colab_supervisor tarafindan cagirilir):
     ~/venvs/vllm/bin/python scripts/bench_vllm_v2/per_checkpoint.py \
         --checkpoint /mnt/d/bozkurt_ckpts/300m_max-step002000.pt \
         --tag-prefix 300m --model-name bozkurt-300m \
         --out runs/bench_vllm_v2/300m
  2. HF izleme dongusu modu:
     ~/venvs/vllm/bin/python scripts/bench_vllm_v2/per_checkpoint.py \
         --repo alztrk/bozkurt-work --tag-prefix 300m --model-name bozkurt-300m \
         --work checkpoints/bench_vllm_v2/300m --out runs/bench_vllm_v2/300m

Akis (checkpoint basina):
  export_inference (safetensors) -> prepare_model (HF dizin)
  -> serve.sh -> run_bench.py (v2) -> stop.sh -> gecici dosyalari temizle
  -> summarize_checkpoints.py ile SUMMARY.md/SUMMARY.json guncelle.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STOP_FILE = Path("/tmp/stop_per_ckpt")
STOP_FILE_V2 = Path("/tmp/stop_per_ckpt_v2")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def extract_step(name: str) -> str | None:
    match = re.search(r"step[_-]?0*(\d+)", str(name), flags=re.IGNORECASE)
    return match.group(1) if match else None


def list_checkpoints(repo: str, prefix: str = "") -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(
        f for f in files
        if f.endswith(".pt")
        and "-step" in f
        and (not prefix or f.startswith(prefix))
    )


def load_processed(state_file: Path) -> set[str]:
    return set(state_file.read_text(encoding="utf-8").split()) if state_file.exists() else set()


def run_cmd(cmd: list[str], env: dict[str, str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, env=env, capture_output=True, text=True, **kwargs)


def run_checkpoint(
    pt_path: Path,
    *,
    tag_prefix: str,
    work: Path,
    out: Path,
    vocab: Path,
    model_name: str,
    max_model_len: int,
    gpu_mem_util: str,
    port: int,
    repeat: int,
    bootstrap: int,
    context_lengths: list[int] | None,
    delete_source_pt: bool = False,
    keep_hf_dir: bool = False,
) -> dict:
    step = extract_step(pt_path.name)
    tag = f"{tag_prefix}-step{int(step):06d}" if step else f"{tag_prefix}-{pt_path.stem}"
    incoming = work / "incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    st_path = incoming / f"{tag}.safetensors"
    hf_dir = work / f"{tag}-hf"
    out_dir = out / tag

    base_env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    serve_env = dict(
        base_env,
        MODEL_DIR=str(hf_dir),
        SERVED_MODEL_NAME=model_name,
        MAX_MODEL_LEN=str(max_model_len),
        GPU_MEM_UTIL=str(gpu_mem_util),
        PORT=str(port),
    )

    try:
        log(f"{tag}: safetensors + HF dizin hazirlaniyor")
        res = run_cmd(
            [sys.executable, str(REPO / "scripts/colab_train/export_inference.py"),
             str(pt_path), "--out", str(st_path)],
            base_env,
        )
        if res.returncode != 0:
            raise RuntimeError(f"export_inference: {(res.stderr or res.stdout)[-800:]}")

        res = run_cmd(
            [sys.executable, str(REPO / "scripts/bench_vllm_v2/prepare_model.py"),
             "--checkpoint", str(st_path), "--out", str(hf_dir)],
            base_env,
        )
        if res.returncode != 0:
            raise RuntimeError(f"prepare_model: {(res.stderr or res.stdout)[-800:]}")

        log(f"{tag}: vLLM serve baslatiliyor (port={port}, max_len={max_model_len})")
        res = run_cmd(["bash", str(REPO / "scripts/bench_vllm_v2/serve.sh")], serve_env, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(f"serve: {(res.stderr or res.stdout)[-800:]}")

        log(f"{tag}: benchmark v2 kosuluyor (repeat={repeat})")
        bench_cmd = [
            sys.executable, str(REPO / "scripts/bench_vllm_v2/run_bench.py"),
            "--base-url", f"http://localhost:{port}",
            "--model", model_name,
            "--checkpoint", str(pt_path),
            "--vocab", str(vocab),
            "--max-model-len", str(max_model_len),
            "--repeat", str(repeat),
            "--bootstrap", str(bootstrap),
            "--out", str(out_dir),
        ]
        if step is not None:
            bench_cmd += ["--step", str(int(step))]
        if context_lengths:
            bench_cmd += ["--context-lengths", *[str(x) for x in context_lengths]]

        res = run_cmd(bench_cmd, base_env, timeout=3600)
        if res.returncode not in (0, 1):
            raise RuntimeError(f"run_bench (rc={res.returncode}): {(res.stderr or res.stdout)[-800:]}")
        log(f"{tag}: benchmark tamamlandi (rc={res.returncode})")
    finally:
        run_cmd(["bash", str(REPO / "scripts/bench_vllm_v2/stop.sh")], base_env)
        st_path.unlink(missing_ok=True)
        if delete_source_pt:
            pt_path.unlink(missing_ok=True)
        if not keep_hf_dir and hf_dir.is_dir():
            shutil.rmtree(hf_dir, ignore_errors=True)

    # Ozet tabloyu guncelle
    sum_res = run_cmd(
        [sys.executable, str(REPO / "scripts/bench_vllm_v2/summarize_checkpoints.py"),
         "--runs", str(out),
         "--out", str(out / "SUMMARY.md"),
         "--json", str(out / "SUMMARY.json")],
        base_env,
    )
    if sum_res.returncode == 0:
        log(f"{tag}: ozet guncellendi ({out / 'SUMMARY.md'})")

    report_path = out_dir / "bench.json"
    summary_payload: dict = {
        "tag": tag,
        "step": int(step) if step else None,
        "report": str(report_path),
        "summary_md": str(out / "SUMMARY.md"),
    }
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            total = report.get("total") or {}
            summary_payload["raw_score"] = total.get("raw")
            summary_payload["normalized_score"] = total.get("normalized")
            summary_payload["errors"] = len(report.get("errors") or [])
        except Exception:
            pass
    print("VLLM_BENCH_RESULT:" + json.dumps(summary_payload, ensure_ascii=False), flush=True)
    return summary_payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="Tek yerel .pt checkpoint dosyasi (verilirse dongu acilmaz)")
    parser.add_argument("--repo", default="alztrk/bozkurt-work",
                        help="Izlenecek HF dataset reposu")
    parser.add_argument("--hf-prefix", default="",
                        help="HF reposunda filtrelenecek dizin oneki (orn. checkpoints/)")
    parser.add_argument("--tag-prefix", default="bozkurt")
    parser.add_argument("--model-name", default="bozkurt-50m")
    parser.add_argument("--work", type=Path,
                        default=REPO / "checkpoints" / "bench_vllm_v2")
    parser.add_argument("--out", type=Path,
                        default=REPO / "runs" / "bench_vllm_v2")
    parser.add_argument("--vocab", type=Path,
                        default=REPO / "data" / "v6_tokenizer" / "final_bpe_16k.vocab")
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-mem-util", default="0.3")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--context-lengths", type=int, nargs="*", default=None)
    parser.add_argument("--max-hours", type=float, default=6.0)
    parser.add_argument("--poll-s", type=int, default=120)
    parser.add_argument("--keep-hf-dir", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    # Tek yerel checkpoint modu
    if args.checkpoint is not None:
        if not args.checkpoint.exists():
            print(f"Checkpoint bulunamadi: {args.checkpoint}", file=sys.stderr)
            return 2
        run_checkpoint(
            args.checkpoint,
            tag_prefix=args.tag_prefix,
            work=args.work,
            out=args.out,
            vocab=args.vocab,
            model_name=args.model_name,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
            port=args.port,
            repeat=args.repeat,
            bootstrap=args.bootstrap,
            context_lengths=args.context_lengths,
            delete_source_pt=False,
            keep_hf_dir=args.keep_hf_dir,
        )
        return 0

    # HF izleme dongusu modu
    from huggingface_hub import hf_hub_download

    state_file = args.work / "processed.txt"
    deadline = time.time() + args.max_hours * 3600
    while time.time() < deadline and not STOP_FILE.exists() and not STOP_FILE_V2.exists():
        try:
            done = load_processed(state_file)
            pending = [n for n in list_checkpoints(args.repo, args.hf_prefix) if n not in done]
        except Exception as exc:  # noqa: BLE001
            log(f"repo listelenemedi: {type(exc).__name__}: {exc}"[:160])
            pending = []
        for name in pending:
            if STOP_FILE.exists() or STOP_FILE_V2.exists():
                break
            try:
                log(f"indiriliyor: {name}")
                pt = Path(hf_hub_download(
                    args.repo, name, repo_type="dataset",
                    local_dir=str(args.work / "incoming"),
                ))
                run_checkpoint(
                    pt,
                    tag_prefix=args.tag_prefix,
                    work=args.work,
                    out=args.out,
                    vocab=args.vocab,
                    model_name=args.model_name,
                    max_model_len=args.max_model_len,
                    gpu_mem_util=args.gpu_mem_util,
                    port=args.port,
                    repeat=args.repeat,
                    bootstrap=args.bootstrap,
                    context_lengths=args.context_lengths,
                    delete_source_pt=True,
                    keep_hf_dir=args.keep_hf_dir,
                )
                with state_file.open("a", encoding="utf-8") as handle:
                    handle.write(name + "\n")
            except Exception as exc:  # noqa: BLE001 - dongu devam eder
                log(f"{name} HATA: {type(exc).__name__}: {exc}"[:200])
        time.sleep(args.poll_s)
    log("dongu bitti")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
