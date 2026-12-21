"""A100 batch/compile supurmesi: kisa kosularda tok/s olcer.

VM'de `colab exec -s <oturum> -f sweep_a100.py` ile calistirilir.
Sonuclar /content/work/sweep.json dosyasina yazilir.
"""
import json
import os
import subprocess
import sys

ROOT = "/content/bozkurt"
WORK = "/content/work"
DATA = "/content/data/tokenized_v7"
VOCAB = f"{ROOT}/data/v6_tokenizer/final_bpe_16k.vocab"

BASE = [
    sys.executable, "-m", "bozkurt.train",
    "--data", DATA, "--vocab", VOCAB, "--model-size", "50m",
    "--precision", "bf16", "--optimizer", "schedule_free", "--native-sf",
    "--embedding-scale", "sqrt_d", "--learning-rate", "1e-3",
    "--sf-beta1", "0.9", "--sf-beta2", "0.998", "--warmup-steps", "100",
    "--sequence-length", "512", "--rope-cache",
    "--eval-interval", "100000", "--eval-batches", "1",
    "--checkpoint-interval", "100000", "--steps", "220",
]

CONFIGS = [
    ("bt4096", ["--batch-size", "8"]),
    ("bt8192", ["--batch-size", "16"]),
    ("bt16384", ["--batch-size", "32"]),
    ("bt32768", ["--batch-size", "64"]),
    ("bt65536", ["--batch-size", "128"]),
    ("bt16384_compile", ["--batch-size", "32", "--compile",
                         "--compile-mode", "default"]),
]

env = dict(os.environ, PYTHONPATH=f"{ROOT}/src", BOZKURT_SF_BUILD="1",
           PYTHONUNBUFFERED="1")
results = {}
for name, extra in CONFIGS:
    out = f"{WORK}/sweep_{name}.pt"
    metrics = f"{WORK}/sweep_{name}.metrics.jsonl"
    for path in (out, metrics):
        if os.path.exists(path):
            os.remove(path)
    cmd = BASE + extra + ["--output", out]
    print(f"[sweep] {name} basladi", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, env=env,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[sweep] {name} HATA:", proc.stderr.splitlines()[-3:], flush=True)
        results[name] = {"error": proc.stderr.splitlines()[-1][:120]}
        continue
    recs = []
    if os.path.exists(metrics):
        for line in open(metrics, errors="replace"):
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("event") == "train":
                recs.append(rec)
    speeds = [r["tokens_per_second"] for r in recs[1:] if "tokens_per_second" in r]
    vram = max((r.get("peak_vram_gib") or 0) for r in recs) if recs else 0
    results[name] = {
        "tok_s": sum(speeds) / len(speeds) if speeds else 0,
        "vram_gib": vram,
    }
    print(f"[sweep] {name}: {results[name]['tok_s']:.0f} tok/s, "
          f"VRAM {vram:.2f} GiB", flush=True)

with open(f"{WORK}/sweep.json", "w") as handle:
    json.dump(results, handle, indent=2)
print("[sweep] bitti:", json.dumps(results, indent=1), flush=True)
