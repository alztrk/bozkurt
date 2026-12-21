"""1B egitimi sonrasi A100 GPU isleri (tek GPU sureci kuralina uygun, sirali).

Adimlar:
  0) Inference checkpoint ihraci (CPU, GPU kullanmaz).
  1) compile + safetensors checkpoint/resume dogrulamasi (gorev 1'in A100 ayagi).
  2) 32K/65K + compile hiz supurmesi.
  3) compile mode A/B: default / reduce-overhead / max-autotune-no-cudagraphs (16K batch).
  4) fused-rms-norm A/B (compile default altinda, 16K batch).
  5) SDPA attention backend raporu (profil kernel adlarindan).

Sonuclar adim adim /content/work/a100_after.json'a yazilir.
"""
import json
import os
import subprocess
import sys

ROOT = "/content/bozkurt"
WORK = "/content/work"
DATA = "/content/data/tokenized_v7"
VOCAB = f"{ROOT}/data/v6_tokenizer/final_bpe_16k.vocab"
PY = sys.executable
OUT = f"{WORK}/a100_after.json"

BASE_ENV = dict(os.environ, PYTHONPATH=f"{ROOT}/src", BOZKURT_SF_BUILD="1",
                PYTHONUNBUFFERED="1")

results = {}


def save() -> None:
    with open(OUT, "w") as handle:
        json.dump(results, handle, indent=1)


def run_train(extra, out_name, steps=220):
    out = f"{WORK}/{out_name}.pt"
    metrics = f"{WORK}/{out_name}.metrics.jsonl"
    for path in (out, metrics):
        if os.path.exists(path):
            os.remove(path)
    cmd = [PY, "-m", "bozkurt.train",
           "--data", DATA, "--vocab", VOCAB, "--model-size", "50m",
           "--precision", "bf16", "--optimizer", "schedule_free", "--native-sf",
           "--embedding-scale", "sqrt_d", "--learning-rate", "1.5e-3",
           "--sf-beta1", "0.9", "--sf-beta2", "0.998", "--warmup-steps", "100",
           "--sequence-length", "512", "--rope-cache",
           "--eval-interval", "100000", "--eval-batches", "1",
           "--checkpoint-interval", "100000", "--steps", str(steps),
           "--output", out] + extra
    proc = subprocess.run(cmd, cwd=ROOT, env=BASE_ENV, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"error": (proc.stderr.splitlines() or [""])[-1][:160]}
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
    return {"tok_s": round(sum(speeds) / len(speeds), 1) if speeds else 0,
            "vram_gib": round(vram, 2), "steps": len(recs)}


# 0) inference checkpoint
proc = subprocess.run([PY, f"{ROOT}/scripts/colab_train/export_inference.py",
                       f"{WORK}/50m_pretrain.pt",
                       "--out", f"{WORK}/50m_inference.safetensors"],
                      cwd=ROOT, env=BASE_ENV, capture_output=True, text=True)
results["inference"] = {"returncode": proc.returncode,
                        "tail": (proc.stdout or proc.stderr).strip().splitlines()[-2:]}
save()
print("[0] inference:", results["inference"], flush=True)

# 1) compile + safetensors resume
env = dict(BASE_ENV, RESUME_CHECK_COMPILE="1",
           RESUME_CHECK_TMP=f"{WORK}/resume_check",
           RESUME_CHECK_DATA=DATA, RESUME_CHECK_VOCAB=VOCAB)
proc = subprocess.run([PY, f"{ROOT}/scripts/colab_train/resume_check.py"],
                      cwd=ROOT, env=env, capture_output=True, text=True)
lines = (proc.stdout or "").splitlines()
results["resume_compile"] = {
    "returncode": proc.returncode,
    "sonuc": next((l for l in lines if l.startswith("SONUC")), None),
    "kontrol": next((l for l in lines if l.startswith("[kontrol]")), None),
    "tail": lines[-6:] if lines else (proc.stderr or "").splitlines()[-3:],
}
save()
print("[1] resume compile:", results["resume_compile"]["sonuc"], flush=True)

# 2) 32K/65K compile supurmesi
proc = subprocess.run([PY, f"{ROOT}/scripts/colab_train/sweep_a100.py"],
                      cwd=ROOT, env=BASE_ENV, capture_output=True, text=True)
try:
    results["sweep_compile"] = json.load(open(f"{WORK}/sweep2.json"))
except Exception:
    results["sweep_compile"] = {"error": (proc.stderr.splitlines() or [""])[-1][:160]}
save()
print("[2] sweep:", results["sweep_compile"], flush=True)

# 3) compile mode A/B (16K batch = 32x512)
modes = {}
for mode in ("default", "reduce-overhead", "max-autotune-no-cudagraphs"):
    modes[mode] = run_train(["--batch-size", "32", "--compile",
                             "--compile-mode", mode], f"mode_{mode}")
    save()
    print(f"[3] {mode}:", modes[mode], flush=True)
results["compile_modes"] = modes
save()

# 4) fused-rms-norm A/B (compile default, 16K batch)
rms = {}
for arm, extra in (("kapali", []), ("acik", ["--fused-rms-norm"])):
    rms[arm] = run_train(["--batch-size", "32", "--compile",
                          "--compile-mode", "default"] + extra, f"rms_{arm}")
    save()
    print(f"[4] fused-rms-norm {arm}:", rms[arm], flush=True)
results["fused_rms_norm"] = rms
save()

# 5) SDPA backend raporu
try:
    import torch
    from bozkurt.evaluate import load_model
    device = torch.device("cuda")
    model, payload = load_model(f"{WORK}/50m_pretrain.pt", device)
    ids = torch.randint(0, 1000, (8, 512), device=device)
    with torch.no_grad():
        for _ in range(3):
            model(ids)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            model(ids)
    names = sorted({evt.key for evt in prof.key_averages()
                    if any(k in evt.key.lower()
                           for k in ("attention", "flash", "fmha", "softmax"))})
    results["sdpa"] = {"kernel_adlari": names[:10],
                       "flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
                       "mem_efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
                       "math_enabled": torch.backends.cuda.math_sdp_enabled()}
except Exception as exc:  # noqa: BLE001
    results["sdpa"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
save()
print("[5] sdpa:", results["sdpa"], flush=True)

print("[bitti]", json.dumps(results, indent=1)[:2000], flush=True)
