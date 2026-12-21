"""16K batch + compile icin kisa LR pilotu (~62M token/kol).

VM'de `colab exec -s <oturum> -f lr_pilot_a100.py` ile calistirilir.
Sonuclar /content/work/lr_pilot.json dosyasina yazilir.
"""
import json
import os
import subprocess
import sys

ROOT = "/content/bozkurt"
WORK = "/content/work"
DATA = "/content/data/tokenized_v7"
VOCAB = f"{ROOT}/data/v6_tokenizer/final_bpe_16k.vocab"
STEPS = 3800  # 3800 x 16384 ~ 62M token

BASE = [
    sys.executable, "-m", "bozkurt.train",
    "--data", DATA, "--vocab", VOCAB, "--model-size", "50m",
    "--precision", "bf16", "--optimizer", "schedule_free", "--native-sf",
    "--embedding-scale", "sqrt_d",
    "--sf-beta1", "0.9", "--sf-beta2", "0.998", "--warmup-steps", "200",
    "--batch-size", "32", "--sequence-length", "512",
    "--rope-cache", "--compile", "--compile-mode", "default",
    "--eval-interval", str(STEPS), "--eval-batches", "20",
    "--checkpoint-interval", "100000", "--steps", str(STEPS),
]

env = dict(os.environ, PYTHONPATH=f"{ROOT}/src", BOZKURT_SF_BUILD="1",
           PYTHONUNBUFFERED="1")
results = {}
for lr in ("1e-3", "1.5e-3", "2e-3"):
    name = f"lr{lr.replace('.', '')}"
    out = f"{WORK}/pilot_{name}.pt"
    metrics = f"{WORK}/pilot_{name}.metrics.jsonl"
    for path in (out, metrics):
        if os.path.exists(path):
            os.remove(path)
    print(f"[pilot] lr={lr} basladi", flush=True)
    proc = subprocess.run(
        BASE + ["--learning-rate", lr, "--output", out],
        cwd=ROOT, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        results[name] = {"error": proc.stderr.splitlines()[-1][:140]}
        print("[pilot]", name, "HATA", results[name]["error"], flush=True)
        continue
    speeds, losses = [], []
    for line in open(metrics, errors="replace"):
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("event") == "train" and "tokens_per_second" in rec:
            speeds.append(rec["tokens_per_second"])
        if rec.get("event") in ("validation", "validation_mean"):
            losses.append(rec["validation_loss"])
    results[name] = {
        "lr": lr,
        "tok_s": sum(speeds[1:]) / len(speeds[1:]) if len(speeds) > 1 else 0,
        "val_loss": losses[-1] if losses else None,
        "val_mean": losses[-2] if len(losses) > 1 else (losses[0] if losses else None),
    }
    print(f"[pilot] lr={lr}: {results[name]}", flush=True)

with open(f"{WORK}/lr_pilot.json", "w") as handle:
    json.dump(results, handle, indent=2)
print("[pilot] bitti:", json.dumps(results, indent=1), flush=True)
