"""A/B egitim benchmarki: native fused RMSNorm vs mevcut torch fused yolu.

A (taban) : --fused-rms-norm --rope-cache, BOZKURT_FUSED_RMSNORM=torch
B (native): --fused-rms-norm --rope-cache, BOZKURT_FUSED_RMSNORM=native

Her boyut icin donusumlu sira (ABBA, 2 tur) kosulur; ayni seed, ayni veri.
Ilk log araligi isinma kabul edilip atilir; kalan araliklarin medyani raporlanir.
Ayni anda baska GPU isi calistirilmaz (bu betik kosulari sirayla baslatir).

Ornek:
    .venv\\Scripts\\python.exe scripts/bench_fused_rmsnorm_ab.py --sizes 50m 150m
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "tokenized_v7"
DEFAULT_VOCAB = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"
TMP = Path(os.environ.get("TEMP", ".")) / "bozkurt_ab_rmsnorm"


def gpu_processes() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        )
        return out.stdout.strip() or "(yok)"
    except Exception as exc:  # noqa: BLE001
        return f"(nvidia-smi yok: {exc})"


def run_one(args, size: str, path: str, index: int) -> dict:
    tag = f"{size}_{path}_{index}"
    output = TMP / f"{tag}.pt"
    metrics = output.with_suffix(".metrics.jsonl")
    log = TMP / f"{tag}.log"
    for stale in (output, metrics, log):
        stale.unlink(missing_ok=True)
    env = dict(os.environ)
    env["BOZKURT_FUSED_RMSNORM"] = path
    cmd = [
        sys.executable, "-m", "bozkurt.train",
        "--data", str(args.data),
        "--vocab", str(args.vocab),
        "--model-size", size,
        "--steps", str(args.steps),
        "--batch-size", str(args.batch),
        "--sequence-length", str(args.seq),
        "--precision", "bf16",
        "--log-interval", str(args.log_interval),
        "--warmup-steps", str(args.warmup_steps),
        "--seed", str(args.seed),
        "--fused-rms-norm", "--rope-cache",
        "--eval-interval", "0", "--checkpoint-interval", "0",
        "--output", str(output),
    ]
    started = gpu_processes()
    with open(log, "w", encoding="utf-8") as handle:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=handle,
                       stderr=subprocess.STDOUT, check=True)
    records = []
    for line in metrics.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec.get("event") == "train":
            records.append(rec)
    measured = records[args.drop_intervals:]
    tps = [r["tokens_per_second"] for r in measured]
    return {
        "size": size,
        "path": path,
        "run": index,
        "intervals": len(measured),
        "steps_measured": len(measured) * args.log_interval,
        "tok_s": tps,
        "tok_s_median": statistics.median(tps),
        "tok_s_mean": statistics.mean(tps),
        "tok_s_min": min(tps),
        "tok_s_max": max(tps),
        "loss_by_step": {r["step"]: r["loss"] for r in measured},
        "loss_last": measured[-1]["loss"] if measured else None,
        "vram_gib": max((r.get("peak_vram_gib", 0.0) for r in records), default=0.0),
        "gpu_before": started,
        "gpu_after": gpu_processes(),
        "log": str(log),
    }


def summarize(size: str, runs: list[dict]) -> dict:
    by_path: dict[str, list[dict]] = {}
    for run in runs:
        by_path.setdefault(run["path"], []).append(run)
    summary = {"size": size, "paths": {}}
    for path, items in by_path.items():
        pooled = [t for item in items for t in item["tok_s"]]
        losses: dict[int, list[float]] = {}
        for item in items:
            for step, loss in item["loss_by_step"].items():
                losses.setdefault(step, []).append(loss)
        summary["paths"][path] = {
            "runs": [item["run"] for item in items],
            "run_medians": [item["tok_s_median"] for item in items],
            "tok_s_median": statistics.median(pooled),
            "tok_s_mean": statistics.mean(pooled),
            "tok_s_min": min(pooled),
            "tok_s_max": max(pooled),
            "intervals": len(pooled),
            "vram_gib": max(item["vram_gib"] for item in items),
            "loss_last": statistics.mean(i["loss_last"] for i in items),
            "loss_by_step": {s: statistics.mean(v) for s, v in losses.items()},
        }
    a = summary["paths"].get("torch")
    b = summary["paths"].get("native")
    if a and b:
        summary["speedup_median"] = b["tok_s_median"] / a["tok_s_median"]
        common = sorted(set(a["loss_by_step"]) & set(b["loss_by_step"]))
        diffs = [abs(a["loss_by_step"][s] - b["loss_by_step"][s]) for s in common]
        summary["loss_max_abs_diff"] = max(diffs) if diffs else None
        summary["loss_mean_abs_diff"] = statistics.mean(diffs) if diffs else None
        summary["loss_last_diff"] = b["loss_last"] - a["loss_last"]
        summary["vram_diff_gib"] = b["vram_gib"] - a["vram_gib"]
    return summary


def print_summary(summary: dict) -> None:
    print(f"\n### {summary['size']}")
    print(f"{'yol':<8} {'kosu':<10} {'olcum':>6} {'medyan tok/s':>13} "
          f"{'min':>10} {'max':>10} {'VRAM GiB':>9} {'loss':>8}")
    for path, info in summary["paths"].items():
        print(f"{path:<8} {str(info['runs']):<10} {info['intervals']:>6} "
              f"{info['tok_s_median']:>13.0f} {info['tok_s_min']:>10.0f} "
              f"{info['tok_s_max']:>10.0f} {info['vram_gib']:>9.2f} "
              f"{info['loss_last']:>8.4f}")
    if "speedup_median" in summary:
        print(f"native/torch medyan hiz orani: {summary['speedup_median']:.4f}x")
        print(f"loss |A-B|: max {summary['loss_max_abs_diff']:.3e}, "
              f"ort {summary['loss_mean_abs_diff']:.3e}, "
              f"son fark {summary['loss_last_diff']:+.3e}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", default=["50m", "150m"])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--drop-intervals", type=int, default=1,
                        help="atilan isinma araligi sayisi (log-interval basina)")
    parser.add_argument("--rounds", type=int, default=2,
                        help="A/B tur cifti sayisi (her tur iki kosu, sira ABBA)")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--summary", type=Path, default=TMP / "summary.json")
    args = parser.parse_args()

    TMP.mkdir(parents=True, exist_ok=True)
    print(f"torch yolu (A) vs native (B); veri {args.data}; "
          f"batch {args.batch} seq {args.seq} bf16 seed {args.seed}")
    print(f"GPU islemleri (baslangic): {gpu_processes()}")
    summaries = []
    for size in args.sizes:
        runs = []
        index = 0
        for rnd in range(args.rounds):
            order = ["torch", "native"] if rnd % 2 == 0 else ["native", "torch"]
            for path in order:
                index += 1
                print(f"[{size}] kosu {index}: {path} ...", flush=True)
                result = run_one(args, size, path, index)
                print(f"[{size}] kosu {index}: medyan "
                      f"{result['tok_s_median']:.0f} tok/s, "
                      f"VRAM {result['vram_gib']:.2f} GiB, "
                      f"loss {result['loss_last']:.4f}", flush=True)
                runs.append(result)
        summary = summarize(size, runs)
        summaries.append(summary)
        print_summary(summary)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nozet: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
