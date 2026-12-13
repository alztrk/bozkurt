"""Uctan uca sentetik hat smoke testi: filtre -> tokenizer -> egitim -> ornek.

Kullanim: .venv\\Scripts\\python.exe scripts\\e2e_smoke.py [--work DIR]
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Uctan uca sentetik hat smoke testi.")
    parser.add_argument("--work", type=Path, default=Path(tempfile.mkdtemp(prefix="bozkurt-e2e-")))
    args = parser.parse_args()
    work = args.work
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


if __name__ == "__main__":
    raise SystemExit(main())
