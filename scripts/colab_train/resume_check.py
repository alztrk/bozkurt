"""Compile + safetensors checkpoint/resume dogrulamasi (yerel GPU, kisa).

Senaryolar:
  a) Kesintisiz 4 adim kosu (referans).
  b) 2 adim kosu -> ayni ciktidan 4 adime resume.
  c) Ciktı silinir, yalniz mirror kalir -> mirror'dan 4 adime resume.
Kontroller: adim sayaci devam ediyor mu, optimizer/RNG/sampler durumu payload'da
var mi, final validation loss referansa yakin mi (SDPA geri yayilimi
deterministik olmadigi icin birebir esitlik beklenmez).
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
TMP = Path(os.environ.get(
    "RESUME_CHECK_TMP", r"C:\Users\agnes\AppData\Local\Temp\opencode\resume_check"))
DATA = Path(os.environ.get("RESUME_CHECK_DATA", str(ROOT / "data/tokenized_v7")))
VOCAB = Path(os.environ.get(
    "RESUME_CHECK_VOCAB", str(ROOT / "data/v6_tokenizer/final_bpe_16k.vocab")))
OUT = TMP / "run.pt"
MIRROR = TMP / "mirror"
METRICS = TMP / "run.metrics.jsonl"
USE_COMPILE = os.environ.get("RESUME_CHECK_COMPILE", "1") == "1"

CMD = [
    PY, "-m", "bozkurt.train",
    "--data", str(DATA),
    "--vocab", str(VOCAB),
    "--model-size", "50m", "--batch-size", "8", "--sequence-length", "512",
    "--precision", "bf16", "--optimizer", "schedule_free", "--native-sf",
    "--embedding-scale", "sqrt_d", "--learning-rate", "1e-3",
    "--sf-beta1", "0.9", "--sf-beta2", "0.998", "--warmup-steps", "10",
    "--rope-cache",
    "--checkpoint-format", "safetensors",
    "--eval-interval", "2", "--eval-batches", "4",
    "--checkpoint-interval", "2",
    "--output", str(OUT),
    "--checkpoint-mirror-dir", str(MIRROR), "--checkpoint-mirror-keep", "2",
    "--auto-resume",
]
if USE_COMPILE:
    CMD += ["--compile", "--compile-mode", "default"]


def _clear_all() -> None:
    import shutil
    for suffix in (".pt", ".safetensors", ".json", ".sha256"):
        path = OUT.with_suffix(suffix)
        if path.exists():
            path.unlink()
    if METRICS.exists():
        METRICS.unlink()
    if MIRROR.exists():
        shutil.rmtree(MIRROR)


def run(steps: int, label: str) -> dict:
    if METRICS.exists():
        METRICS.unlink()
    cmd = CMD + ["--steps", str(steps)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[{label}] HATA:", proc.stderr.splitlines()[-1][:160])
        return {"error": proc.stderr.splitlines()[-1][:160]}
    recs = []
    for line in METRICS.read_text(errors="replace").splitlines():
        try:
            recs.append(json.loads(line))
        except Exception:
            continue
    train = [r for r in recs if r.get("event") == "train"]
    val = [r for r in recs if r.get("event") == "validation"]
    return {
        "steps": [r["step"] for r in train],
        "loss": train[-1]["loss"] if train else None,
        "val": val[-1]["validation_loss"] if val else None,
        "mirror_used": "Mirror'dan checkpoint geri yuklendi" in proc.stdout,
    }


def payload_checks() -> dict:
    from bozkurt.checkpoint import load_checkpoint
    loaded = load_checkpoint(OUT.with_suffix(".safetensors"))
    meta = loaded.get("meta") or {}
    rng = loaded.get("rng") or {}
    opt = loaded.get("optimizer") or {}
    opt_state = opt.get("state") or {}
    first = next(iter(opt_state.values()), {}) if opt_state else {}
    return {
        "optimizer_param_gruplari_var": bool(opt_state),
        "optimizer_state_anahtarlari": sorted(first)[:6],
        "rng_torch": rng.get("torch") is not None,
        "rng_cuda": rng.get("cuda") is not None,
        "rng_python": rng.get("python") is not None,
        "batcher_rng": meta.get("batcher_rng_state") is not None,
        "adim": meta.get("step"),
        "token": meta.get("tokens_processed"),
    }


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    _clear_all()

    print("[a] kesintisiz 4 adim")
    ref = run(4, "a")
    print("   ", ref)
    payload = payload_checks()
    print("    payload:", payload)

    print("[b] 2 adim -> resume ile 4 adime")
    _clear_all()
    run(2, "b0")
    resumed = run(4, "b")
    print("   ", resumed)

    print("[c] cikti sil -> mirror'dan resume")
    for suffix in (".pt", ".safetensors", ".json", ".sha256"):
        path = OUT.with_suffix(suffix)
        if path.exists():
            path.unlink()
    if METRICS.exists():
        METRICS.unlink()
    mir = run(6, "c")
    print("   ", mir)

    ref_val = ref.get("val") or 0
    checks = {
        "b_adimlari_devam_etti": bool(resumed.get("steps") and min(resumed["steps"]) >= 3),
        "c_mirror_kullanildi": bool(mir.get("mirror_used")),
        "c_adimlari_devam_etti": bool(mir.get("steps")) and max(mir["steps"]) == 6,
        "b_val_referansa_yakin": bool(resumed.get("val")) and abs(resumed["val"] - ref_val) < 0.15,
        "optimizer_rng_sampler_payloadda": all([
            payload["optimizer_param_gruplari_var"], payload["rng_torch"],
            payload["rng_cuda"], payload["rng_python"], payload["batcher_rng"]]),
    }
    print("[kontrol]", json.dumps(checks, indent=1))
    print("SONUC:", "GECTI" if all(checks.values()) else "KALDI")
