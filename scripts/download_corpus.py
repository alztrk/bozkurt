"""MIT lisansli HF veri setlerinden TR/EN kategorili ham derlem indirir.

Kullanim:
    pip install -r requirements-corpus.txt
    python scripts/download_corpus.py --lang en --category math --limit 100
    python scripts/download_corpus.py --lang all

Ayrica bkz. research/corpus-plan.md (lisans dogrulamalari ve acik kararlar).
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET_RECORD_CHARS = 600
SHARD_MAX_BYTES = 4 * 1024 * 1024


class ShardWriter:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records: list[str] = []
        self.bytes_written = 0
        self.shard_index = 0
        self.total_records = 0

    def add(self, record: str) -> None:
        self.records.append(record)
        self.bytes_written += len(record.encode("utf-8")) + 2
        if self.bytes_written >= SHARD_MAX_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.records:
            return
        path = self.directory / f"shard_{self.shard_index:05d}.txt"
        path.write_text("\n\n".join(self.records) + "\n", encoding="utf-8")
        self.total_records += len(self.records)
        self.shard_index += 1
        self.records = []
        self.bytes_written = 0


def _load(name: str, config: str | None = None, split: str = "train"):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit(
            "datasets kutuphanesi eksik: pip install -r requirements-corpus.txt"
        ) from error
    if config:
        return load_dataset(name, config, split=split, streaming=False)
    return load_dataset(name, split=split, streaming=False)


def _clean_gsm8k_answer(answer: str) -> str:
    # <<48/2=24>> bicimindeki hesaplayici ek aciklamalarini metinden soker.
    return re.sub(r"<<[^>]*>>", "", answer).strip()


def download_gsm8k_en(writer: ShardWriter, limit: int | None) -> None:
    dataset = _load("openai/gsm8k", "main")
    for index, row in enumerate(dataset):
        if limit is not None and index >= limit:
            break
        writer.add(
            f"Question: {row['question']}\nAnswer: {_clean_gsm8k_answer(row['answer'])}"
        )
    writer.flush()


def download_hendrycks_math(writer: ShardWriter, limit: int | None) -> None:
    configs = [
        "algebra", "counting_and_probability", "geometry",
        "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
    ]
    written = 0
    for config in configs:
        dataset = _load("EleutherAI/hendrycks_math", config)
        for row in dataset:
            if limit is not None and written >= limit:
                writer.flush()
                return
            writer.add(f"Problem: {row['problem']}\nSolution: {row['solution']}")
            written += 1
    writer.flush()


def download_gsm8k_tr(writer: ShardWriter, limit: int | None) -> None:
    dataset = _load("berhaan/Turkish-gsm8k")
    for index, row in enumerate(dataset):
        if limit is not None and index >= limit:
            break
        question = row.get("question") or row.get("soru") or ""
        answer = row.get("answer") or row.get("cevap") or ""
        if question and answer:
            writer.add(f"Soru: {question}\nCevap: {_clean_gsm8k_answer(answer)}")
    writer.flush()


def download_turkish_sentences(writer: ShardWriter, limit: int | None) -> None:
    dataset = _load("NumanKaanKaratas/turkish-sentences")
    buffer: list[str] = []
    buffer_chars = 0
    written = 0
    for row in dataset:
        sentence = str(row["text"]).strip()
        if not sentence:
            continue
        buffer.append(sentence)
        buffer_chars += len(sentence) + 1
        if buffer_chars >= TARGET_RECORD_CHARS:
            writer.add(" ".join(buffer))
            written += 1
            buffer = []
            buffer_chars = 0
            if limit is not None and written >= limit:
                break
    if buffer:
        writer.add(" ".join(buffer))
    writer.flush()


# (dil, kategori) -> (islev, aciklama). Kapali girdiler bilerek hata verir.
REGISTRY = {
    ("en", "math"): (download_gsm8k_en, "openai/gsm8k (MIT)"),
    ("tr", "math"): (download_gsm8k_tr, "berhaan/Turkish-gsm8k (MIT)"),
}

PENDING = {
    ("en", "code"): "bigcode/the-stack: lisans 'other' + kapili erisim; karar bekleniyor (bkz. corpus-plan.md)",
    ("en", "general"): "segyges/OpenWebText2: MIT dogrulandi; streaming ornekleme adimi yazilacak",
    ("en", "history"): "ayri MIT tarih derlemi yok; genel metinden anahtar-kelime etiketi plani",
    ("en", "culture"): "genel havuzdan anahtar-kelime etiketi plani; hazir MIT kaynak yok",
    ("tr", "culture"): "genel havuzdan anahtar-kelime etiketi plani; hazir MIT kaynak yok",
    ("tr", "history"): "MIT'li Turkce tarih/genel metin bulunamadi; lisans esnetme karari bekleniyor",
    ("tr", "code"): "MIT'li Turkce kod derlemi bulunamadi; bkz. corpus-plan.md bolum 3",
}
REGISTRY[("tr", "general")] = (download_turkish_sentences, "NumanKaanKaratas/turkish-sentences (MIT)")


def main() -> int:
    parser = argparse.ArgumentParser(description="MIT'li HF derlem indirici (TR/EN kategorili).")
    parser.add_argument("--lang", choices=("tr", "en", "all"), default="all")
    parser.add_argument("--category", choices=("code", "math", "history", "culture", "general"))
    parser.add_argument("--out-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--limit", type=int, help="veri seti basina kayit siniri (smoke icin)")
    args = parser.parse_args()

    langs = ("tr", "en") if args.lang == "all" else (args.lang,)
    categories = (
        (args.category,) if args.category else ("code", "math", "history", "culture", "general")
    )
    for lang in langs:
        for category in categories:
            key = (lang, category)
            writer = ShardWriter(args.out_root / lang / category)
            if key in REGISTRY:
                func, label = REGISTRY[key]
                print(f"[{lang}/{category}] {label} indiriliyor...")
                func(writer, args.limit)
                print(f"  yazilan kayit: {writer.total_records}")
            else:
                reason = PENDING.get(key, "aday yok")
                print(f"[{lang}/{category}] ATLANDI: {reason}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
