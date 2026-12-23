"""Colab VM'inde egitimi hazirlar ve arka planda baslatir (idempotent).

Kabuk tarafindan `colab exec -s <oturum> --env HF_TOKEN=... -f vm_setup.py`
ile cagrilir. Her cagrida:
  1. paket zipini acar (varsa),
  2. veri yoksa HF private repodan indirir (tokenized_v7),
  3. checkpoint aynasini HF'den indirir (varsa),
  4. egitim zaten calisiyorsa dokunmaz; degilse arka planda baslatir,
  5. checkpoint senkron dongusunu arka planda baslatir.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/bozkurt")
WORK = Path("/content/work")
DATA_DIR = Path("/content/data")
BUNDLE = Path("/content/colab_train_bundle.zip")

DATA_REPO = os.environ.get("DATA_REPO", "")  # HF veri aynasi kaldirildi; gerekirse acikca verilir
CKPT_REPO = os.environ.get("CKPT_REPO", "alztrk/bozkurt-50m-pretrain")
HF_TOKEN = os.environ.get("HF_TOKEN", "")

MODEL_SIZE = os.environ.get("TRAIN_MODEL_SIZE", "50m")
TOTAL_STEPS = int(os.environ.get("TRAIN_STEPS", "244141"))
BATCH_SIZE = int(os.environ.get("TRAIN_BATCH_SIZE", "8"))
SEQ_LEN = int(os.environ.get("TRAIN_SEQ_LEN", "512"))
LEARNING_RATE = os.environ.get("TRAIN_LR", "1e-3")
WARMUP = int(os.environ.get("TRAIN_WARMUP", "1000"))
COMPILE = os.environ.get("TRAIN_COMPILE", "0") == "1"
INIT_FROM = os.environ.get("TRAIN_INIT_FROM")  # yeni faz (midtraining/SFT) baslangici

OUTPUT = Path(os.environ.get("TRAIN_OUTPUT", str(WORK / "50m_pretrain.pt")))
MIRROR = Path(os.environ.get("TRAIN_MIRROR_DIR", str(WORK / "mirror")))
STATE = Path(os.environ.get("TRAIN_STATE", str(WORK / "state.json")))
TRAIN_LOG = Path(os.environ.get("TRAIN_LOG", str(WORK / "train.log")))
SYNC_LOG = WORK / "sync.log"


def log(msg: str) -> None:
    print(f"[vm] {msg}", flush=True)


def run(cmd, **kwargs):
    log("calistir: " + " ".join(str(c) for c in cmd[:6]))
    return subprocess.run(cmd, check=True, **kwargs)


def accelerator() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=True).stdout.strip()
        return out.splitlines()[0]
    except Exception:
        return "bilinmiyor"


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    if not HF_TOKEN:
        log("HF_TOKEN yok")
        return 2

    if BUNDLE.exists():
        log("paket aciliyor")
        run(["unzip", "-q", "-o", str(BUNDLE), "-d", "/content"])

    # native CUDA uzantisi icin ninja gerekli
    import importlib.util
    if importlib.util.find_spec("ninja") is None:
        log("ninja kuruluyor")
        run([sys.executable, "-m", "pip", "install", "-q", "ninja"])

    from huggingface_hub import snapshot_download

    data_path = DATA_DIR / "tokenized_v7"
    if not data_path.is_dir():
        if not DATA_REPO:
            log("HATA: tokenized_v7 yok ve DATA_REPO tanimli degil - veri "
                "once colab upload ile VM'e konmali ya da DATA_REPO verilmeli")
            return 2
        log("tokenized_v7 indiriliyor (33 GB)")
        snapshot_download(
            repo_id=DATA_REPO, repo_type="dataset", token=HF_TOKEN,
            allow_patterns=["tokenized_v7/**"], local_dir=str(DATA_DIR),
            max_workers=int(os.environ.get("DATA_DOWNLOAD_WORKERS", "32")))
    else:
        log("tokenized_v7 zaten var")

    vocab_path = ROOT / "data/v6_tokenizer/final_bpe_16k.vocab"
    if not vocab_path.exists():
        if not DATA_REPO:
            log("HATA: sozluk yok ve DATA_REPO tanimli degil - final_bpe_16k.vocab "
                "VM'e konmali")
            return 2
        log("sozluk indiriliyor")
        snapshot_download(
            repo_id=DATA_REPO, repo_type="dataset", token=HF_TOKEN,
            allow_patterns=["tokenizer/**"], local_dir=str(DATA_DIR))
        vocab_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(DATA_DIR / "tokenizer/final_bpe_16k.vocab", vocab_path)

    try:
        snapshot_download(
            repo_id=CKPT_REPO, repo_type="dataset", token=HF_TOKEN,
            allow_patterns=["mirror/*"], local_dir=str(WORK))
        log("checkpoint aynasi indirildi")
    except Exception as exc:  # repo henuz yok ya da bos
        log(f"checkpoint aynasi yok: {type(exc).__name__}")

    gpu = accelerator()
    per_step = BATCH_SIZE * SEQ_LEN
    interval = int(os.environ.get(
        "TRAIN_INTERVAL", str(5000 if "A100" in gpu or "H100" in gpu else 2441)))
    log(f"GPU: {gpu}; checkpoint/eval araligi {interval} adim")

    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        PYTHONUNBUFFERED="1",
        BOZKURT_SF_BUILD="1",
        HF_TOKEN=HF_TOKEN,
    )

    pid = None
    if STATE.exists():
        try:
            pid = json.loads(STATE.read_text()).get("pid")
        except Exception:
            pid = None
    alive = False
    if pid:
        try:
            os.kill(int(pid), 0)
            alive = True
        except OSError:
            alive = False
    if alive:
        log(f"egitim zaten calisiyor (PID {pid})")
    else:
        cmd = [
            sys.executable, "-m", "bozkurt.train",
            "--data", str(data_path),
            "--vocab", str(ROOT / "data/v6_tokenizer/final_bpe_16k.vocab"),
            "--model-size", MODEL_SIZE,
            "--steps", str(TOTAL_STEPS),
            "--batch-size", str(BATCH_SIZE),
            "--sequence-length", str(SEQ_LEN),
            "--precision", "bf16",
            "--optimizer", "schedule_free",
            "--native-sf",
            "--embedding-scale", "sqrt_d",
            "--learning-rate", LEARNING_RATE,
            "--sf-beta1", "0.9", "--sf-beta2", "0.998",
            "--warmup-steps", str(WARMUP),
            "--rope-cache",
            "--eval-interval", str(interval),
            "--eval-batches", "10",
            "--checkpoint-interval", str(interval),
            "--output", str(OUTPUT),
            "--checkpoint-mirror-dir", str(MIRROR),
            "--checkpoint-mirror-keep", "2",
        ]
        # yeni faz (init-from) yalnizca hic checkpoint yoksa; varsa her zaman resume
        has_ckpt = OUTPUT.exists() or any(MIRROR.glob(f"{OUTPUT.stem}-step*.pt"))
        if INIT_FROM and not has_ckpt:
            cmd += ["--init-from", INIT_FROM]
        else:
            cmd += ["--auto-resume"]
        if COMPILE:
            cmd += ["--compile", "--compile-mode", "default"]
        log("egitim baslatiliyor: " + " ".join(cmd[3:9]))
        with open(TRAIN_LOG, "ab") as logf:
            proc = subprocess.Popen(
                cmd, cwd=str(ROOT), env=env, stdout=logf,
                stderr=subprocess.STDOUT, start_new_session=True)
        pid = proc.pid
        STATE.write_text(json.dumps({
            "pid": pid, "gpu": gpu, "started": time.time(),
            "steps": TOTAL_STEPS, "per_step": per_step,
        }))
        log(f"egitim arka planda (PID {pid})")
        time.sleep(20)
        tail = "\n".join(TRAIN_LOG.read_text(errors="replace").splitlines()[-6:])
        log("ilk cikti:\n" + tail)

    sync_pid_file = WORK / "sync.pid"
    sync_alive = False
    if sync_pid_file.exists():
        try:
            os.kill(int(sync_pid_file.read_text().strip()), 0)
            sync_alive = True
        except OSError:
            sync_alive = False
    if not sync_alive and not (WORK / "stop_sync").exists():
        sync_script = ROOT / "scripts/colab_train/vm_ckpt_sync.py"
        if sync_script.exists():
            with open(SYNC_LOG, "ab") as logf:
                sp = subprocess.Popen(
                    [sys.executable, str(sync_script)],
                    env=dict(os.environ, HF_TOKEN=HF_TOKEN, CKPT_REPO=CKPT_REPO,
                             MIRROR=str(MIRROR), WORK=str(WORK)),
                    stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
            sync_pid_file.write_text(str(sp.pid))
            log(f"checkpoint senkronu basladi (PID {sp.pid})")
        else:
            log("vm_ckpt_sync.py yok; senkron baslatilmadi")
    elif (WORK / "stop_sync").exists():
        log("stop_sync isareti var; checkpoint senkronu baslatilmadi")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
