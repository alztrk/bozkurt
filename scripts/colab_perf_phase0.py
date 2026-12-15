"""Faz 0 GPU profiling kosucusu (VM'de, onayli 30 dk butce).

Sira: once guvenlik (baska egitim surmuyor mu) -> graph-break kontrolu ->
baseline (profile + segment zamanlama) -> tekli ablasyonlar -> birlesik ->
50M olcek. Her sonuc artimli olarak /content/perf_phase0.json'a yazilir;
sure asilirsa kalan adimlar atlanir. Derleme suresi, steady-state
olcumunden ayri tutulur (run_benchmark olcumu warmup sonrasi baslar).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

# Olculmus analitik FLOP/token (bkz. perf-plan bolum 0): 150M ~1,04 GFLOP, 50M ~0,383 GFLOP
FLOPS_PER_TOKEN = {"150m": 1.04e9, "50m": 0.383e9}
A100_BF16_PEAK = 312e12


def guard_no_training() -> None:
    ps = subprocess.run(
        ["bash", "-lc", "pgrep -af 'bozkurt.train|bozkurt_train' | grep -v pgrep"],
        capture_output=True, text=True)
    if ps.stdout.strip():
        raise SystemExit(f"GUVENLIK: egitim suruyor, Faz 0 baslamiyor:\n{ps.stdout}")
    print("guvenlik: calisan egitim yok", flush=True)


def graph_break_check(data_dir: str) -> dict:
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}", TORCH_LOGS="graph_breaks")
    cmd = [sys.executable, "-m", "bozkurt.benchmark", "--model-size", "50m",
           "--arch", "hybrid", "--steps", "2", "--warmup", "1",
           "--batch-size", "8", "--sequence-length", "512",
           "--optimizer", "normuon", "--data", data_dir]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1200)
    text = (proc.stdout or "") + (proc.stderr or "")
    breaks = text.count("graph break") + text.count("Graph break")
    print(f"graph-break kontrolu: {breaks} gecis, {time.time()-t0:.0f}s, rc={proc.returncode}", flush=True)
    return {"graph_break_mentions": breaks, "seconds": round(time.time() - t0, 1),
            "rc": proc.returncode}


def summarize(name: str, result: dict, model_size: str, cu_per_hour: float,
              wall_seconds: float, steps: int) -> dict:
    tok_s = result["tokens_per_second"]
    flops = FLOPS_PER_TOKEN[model_size]
    steady_seconds = steps * 32 * 2048 / tok_s if model_size == "150m" else None
    row = {
        "name": name, "model_size": model_size,
        "tokens_per_second": round(tok_s),
        "step_latency_s": round(32 * 2048 / tok_s, 4),  # tum kosular b32 x seq2048
        "peak_allocated_gib": result.get("peak_allocated_gib"),
        "peak_reserved_gib": result.get("peak_reserved_gib"),
        "mfu": round(flops * tok_s / A100_BF16_PEAK, 4),
        "flops_per_token": flops,
        "cu_per_billion_tokens": round(cu_per_hour / (tok_s * 3600) * 1e9, 2),
        "wall_seconds_total": round(wall_seconds),
        "compile_warmup_seconds_est": (
            round(wall_seconds - steady_seconds) if steady_seconds else None),
        "segments": result.get("segments"),
        "final_loss": result.get("final_loss"),
    }
    print(f"[{name}] {row['tokens_per_second']} tok/s MFU={row['mfu']} "
          f"CU/1Btok={row['cu_per_billion_tokens']} "
          f"tepeVRAM={row['peak_allocated_gib']}GiB "
          f"derleme+warmup~{row['compile_warmup_seconds_est']}s", flush=True)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Faz 0 performans profili (VM).")
    parser.add_argument("--budget-minutes", type=float, default=30.0)
    parser.add_argument("--cu-per-hour", type=float, default=9.59)
    parser.add_argument("--data", default="/content/data50m4")
    parser.add_argument("--out", default="/content/perf_phase0.json")
    parser.add_argument("--skip-slow", action="store_true",
                        help="max-autotune adimini atla")
    args = parser.parse_args()

    guard_no_training()
    from bozkurt.benchmark import run_benchmark

    started = time.time()
    deadline = started + args.budget_minutes * 60
    results: list[dict] = []

    def save() -> None:
        Path(args.out).write_text(json.dumps(
            {"started": started, "budget_minutes": args.budget_minutes,
             "results": results}, indent=1), encoding="utf-8")

    def over_budget() -> bool:
        return time.time() > deadline

    gb = graph_break_check(args.data)
    results.append({"name": "graph_break_check", **gb})
    save()

    def run(name, model_size="150m", steps=200, **kw):
        if over_budget():
            print(f"ATLANDI (butce): {name}", flush=True)
            return
        base = dict(model_size=model_size, steps=steps, warmup=30, batch_size=32,
                    sequence_length=2048, data_dir=args.data, compile_model=True,
                    arch="hybrid", optimizer_name="normuon", muon_ns="cubic",
                    use_liger=True, timing_segments=True, seed=41)
        base.update(kw)
        t0 = time.time()
        result = run_benchmark(**base)
        wall = time.time() - t0
        row = summarize(name, result, model_size, args.cu_per_hour, wall, steps)
        if "profile" in kw and kw["profile"]:
            row["profile_table"] = result.get("profile_table", "")
            Path(f"/content/perf_profile_{name}.txt").write_text(
                result.get("profile_table", ""), encoding="utf-8")
        results.append(row)
        save()

    # 1) Baseline + Flex/kernel profili (once bu)
    run("baseline150", profile=True, steps=150)
    # 1b) LM head/CE payi: Liger yerine chunked-from-hidden yolu
    run("chunked_ce", use_liger=False, chunked_head=True, steps=150)
    # 2) Optimizer-only ablasyonlar (yeniden derleme yok)
    run("batched_ns", muon_batched_ns=True)
    run("adamw_foreach", adamw_foreach=True)
    run("opt_both", muon_batched_ns=True, adamw_foreach=True)
    # 3) Trunk dokunanlar (yeniden derleme) + birlesik
    run("rope_cache", rope_cache=True)
    run("fused_rms", fused_rms_norm=True)
    run("all_on", muon_batched_ns=True, adamw_foreach=True,
        rope_cache=True, fused_rms_norm=True)
    if not args.skip_slow:
        run("all_on_maxautotune", muon_batched_ns=True, adamw_foreach=True,
            rope_cache=True, fused_rms_norm=True, compile_mode="max-autotune",
            steps=150)
    # 4) Olcek: 50M baseline ve all_on
    run("baseline50", model_size="50m")
    run("all_on50", model_size="50m", muon_batched_ns=True, adamw_foreach=True,
        rope_cache=True, fused_rms_norm=True)

    total = time.time() - started
    print(f"FAZ0_TAMAM sure={total/60:.1f}dk sonuc={len(results)} -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
