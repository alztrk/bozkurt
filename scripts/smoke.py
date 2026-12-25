"""Ortam + forward + uctan uca smoke testleri (birlesik giris noktasi).

check-env : venv, torch, CUDA ve tek bir GPU islemi dogrular (eski check_env.py)
forward   : 50M modelle tek adimlik egitim smoke testi, rastgele tokenlar (eski smoke_forward.py)
e2e       : filtre -> tokenizer -> egitim -> degerlendirme -> ornek sentetik hat (eski e2e_smoke.py)

Kullanim:
    python scripts/smoke.py             # uc asamayi da sirayla kosar
    python scripts/smoke.py check-env   # yalnizca ortam kontrolu
    python scripts/smoke.py forward     # yalnizca forward smoke
    python scripts/smoke.py e2e [--work DIR]

Rust binary'leri native/target/release altinda degilse cargo build yapar.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

TR_PARAS = [
    "Türkiye Cumhuriyeti'nin başkenti Ankara'dır ve şehir İç Anadolu Bölgesi'nde yer alır. Ankara ülkenin siyasi merkezidir ve üniversiteler ile müzeler barındırır. Kızılay meydanı şehrin merkezi kabul edilir ve ulaşım ağı metro ile otobüs hatlarıyla geniştir.",
    "Türk edebiyatının önemli yazarlarından biri olan Orhan Pamuk, İstanbul'u konu alan romanlarıyla tanınır. Eserlerinde şehir hayatı, bellek ve kimlik temaları sıkça işlenir. Nobel ödülü alan ilk Türk yazar olarak dünya çapında tanınmaktadır.",
    "Fotosentez, bitkilerin güneş ışığını enerjiye dönüştürdüğü biyokimyasal bir süreçtir. Klorofil pigmenti ışığı yakalar ve su ile karbondioksiti oksijen ile şekere çevirir. Bu süreç dünya üzerindeki yaşamın temel enerji kaynağını oluşturur.",
]
EN_PARAS = [
    "Machine learning models learn patterns from large amounts of text data by adjusting billions of parameters during training. Modern transformer architectures use attention mechanisms to relate distant tokens in a sequence effectively.",
    "The history of the railway began in the early nineteenth century with steam locomotives in industrial Britain. Rail networks rapidly expanded across Europe and North America, transforming trade, migration, and the daily experience of time itself.",
    "Photosynthesis is the biochemical process by which plants convert sunlight into chemical energy. Chlorophyll absorbs light and uses water plus carbon dioxide to produce oxygen and sugars that fuel growth.",
]


# ------------------------------------------------------------------ check-env

def check_env() -> int:
    """Ortam kontrolu: venv, torch, CUDA ve tek bir GPU islemi dogrular."""
    import numpy as np
    import torch

    print(f"python : {sys.version.split()[0]} ({sys.executable})")
    print(f"numpy  : {np.__version__}")
    print(f"torch  : {torch.__version__}")
    print(f"cuda   : {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("UYARI: CUDA yok — CPU-only torch kurulu olabilir "
              "(Windows'ta PyTorch indeksinden cu128 kurulumu gerekir).")
        return 2
    props = torch.cuda.get_device_properties(0)
    print(f"gpu    : {props.name} | SM {props.major}.{props.minor} | "
          f"{props.total_memory / 1024**3:.1f} GiB")
    x = torch.randn(1024, 1024, device="cuda")
    y = (x @ x).sum().item()
    print(f"gpu matmul kontrol: {y:.3f} (sonlu={y == y and abs(y) != float('inf')})")
    print("OK: ortam saglam.")
    return 0


# -------------------------------------------------------------------- forward

def forward_smoke() -> None:
    """50M modelle tek adimlik egitim smoke testi (rastgele tokenlar)."""
    import torch
    from torch.nn import functional as F

    from bozkurt.config import get_model_config
    from bozkurt.model.transformer import CausalTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = get_model_config("50m")
    model = CausalTransformer(config).to(device)
    print(f"device={device} params={model.parameter_count():,}")

    torch.manual_seed(0)
    ids = torch.randint(0, config.vocab_size, (1, 64), device=device)
    ctx = torch.autocast(device, dtype=torch.bfloat16) if device == "cuda" else _null()
    with ctx:
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, config.vocab_size), ids[:, 1:].reshape(-1))
    loss.backward()
    grad_ok = all(
        p.grad is None or torch.isfinite(p.grad).all()
        for p in model.parameters()
    )
    print(f"logits={tuple(logits.shape)} loss={loss.item():.4f} grads_finite={grad_ok}")


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


# ------------------------------------------------------------------------ e2e

def find_binary(name: str) -> Path:
    for candidate_name in (name, name + ".exe"):
        path = ROOT / "native" / "target" / "release" / candidate_name
        if path.exists():
            return path
    print("Rust binary'leri derleniyor (cargo build --release)...")
    subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(ROOT / "native" / "Cargo.toml")],
        check=True,
    )
    path = ROOT / "native" / "target" / "release" / (name + ".exe" if sys.platform == "win32" else name)
    if not path.exists():
        raise SystemExit(f"binary bulunamadi: {path}")
    return path


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def e2e_smoke(work: Path) -> int:
    """Uctan uca sentetik hat smoke testi: filtre -> tokenizer -> egitim -> ornek."""
    raw = work / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    tr_text = "\n\n".join(TR_PARAS[i % len(TR_PARAS)] for i in range(60))
    en_text = "\n\n".join(EN_PARAS[i % len(EN_PARAS)] for i in range(60))
    (raw / "shard_00000.txt").write_text(tr_text, encoding="utf-8")
    (raw / "shard_00001.txt").write_text(en_text, encoding="utf-8")
    (raw / "shard_00002.txt").write_text("kısa\n\n" + TR_PARAS[0], encoding="utf-8")

    filter_bin = find_binary("filter")
    tokenizer_bin = find_binary("tokenizer")
    filtered = work / "filtered"
    run([str(filter_bin), str(raw), str(filtered), "4"])

    vocab_path = work / "test.vocab"
    manifest = filtered / "language_manifest.csv"
    run([str(tokenizer_bin), "train", str(filtered), str(vocab_path), "1024", "64", str(manifest)])
    tokenized = work / "tokenized"
    run([str(tokenizer_bin), "encode-doc-dir", str(vocab_path), str(filtered), str(tokenized)])

    from bozkurt.config import ModelConfig
    from bozkurt.dataset import Vocab
    from bozkurt.evaluate import evaluate_checkpoint
    from bozkurt.sample import generate_sample
    from bozkurt.train import TrainSettings, train

    vocab = Vocab.load(vocab_path)
    print("vocab boyutu:", vocab.total_size)
    sample_text = vocab.decode_bytes(vocab.encode_document("Ankara başkenttir. The capital is Ankara."))
    assert "Ankara" in sample_text.decode("utf-8"), sample_text

    config = ModelConfig(
        d_model=64, n_layers=2, n_heads=4, ffn_dim=176,
        vocab_size=vocab.total_size, max_seq_len=64,
    )
    settings = TrainSettings(
        data_dir=tokenized, output=work / "model.pt", steps=3,
        model_config_override=config, batch_size=2, warmup_steps=1,
        eval_interval=3, eval_batches=2, checkpoint_interval=100,
        log_interval=1, device="cpu", precision="fp32",
    )
    train(settings)
    print("egitim tamamladi:", settings.output)

    results = evaluate_checkpoint(
        settings.output, tokenized, [64], batches=2, batch_size=2,
        device_name="cpu", precision="fp32",
    )
    print("degerlendirme:", results)
    text = generate_sample(
        settings.output, vocab_path, "Ankara", max_new_tokens=8, device_name="cpu"
    )
    print("ornek uretim:", text[:80].replace("\n", " "))
    print("E2E OK ->", work)
    return 0


# ----------------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("which", nargs="?", default="all",
                        choices=["all", "check-env", "forward", "e2e"],
                        help="kosurulacak asama (varsayilan: hepsi)")
    parser.add_argument("--work", type=Path, default=None,
                        help="e2e icin calisma dizini (varsayilan: gecici)")
    args = parser.parse_args()

    rc = 0
    if args.which in ("all", "check-env"):
        rc |= check_env()
    if args.which in ("all", "forward"):
        forward_smoke()
    if args.which in ("all", "e2e"):
        work = args.work or Path(tempfile.mkdtemp(prefix="bozkurt-e2e-"))
        rc |= e2e_smoke(work)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())