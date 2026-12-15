"""MIT lisansli HF veri setlerinden TR/EN kategorili ham derlem indirir.

Kullanim:
    pip install -r requirements-corpus.txt
    python scripts/download_corpus.py --lang en --category math --limit 100
    python scripts/download_corpus.py --lang all

Ayrica bkz. research/corpus-plan.md (lisans dogrulamalari ve acik kararlar).
"""

import argparse
import json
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
        self._flushed_records = 0

    @property
    def total_records(self) -> int:
        return self._flushed_records + len(self.records)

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
        self._flushed_records += len(self.records)
        self.shard_index += 1
        self.records = []
        self.bytes_written = 0


def _load(name: str, config: str | None = None, split: str = "train", streaming: bool = False):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit(
            "datasets kutuphanesi eksik: pip install -r requirements-corpus.txt"
        ) from error
    kwargs = {"split": split, "streaming": streaming}
    if config:
        return load_dataset(name, config, **kwargs)
    return load_dataset(name, **kwargs)


def _remaining(writer: ShardWriter, limit: int | None) -> int | None:
    if limit is None:
        return None
    return max(0, limit - writer.total_records)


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


def download_en_math(writer: ShardWriter, limit: int | None) -> None:
    download_gsm8k_en(writer, limit)
    remaining = _remaining(writer, limit)
    if remaining is None or remaining > 0:
        download_hendrycks_math(writer, remaining)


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


def download_gsm8k_tr_gold(writer: ShardWriter, limit: int | None) -> None:
    """Yigit-Karaman/GSM8K-TR-Gold train.jsonl (GSM8K'nin ayri TR cevirisi)."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        "Yigit-Karaman/GSM8K-TR-Gold", "train.jsonl", repo_type="dataset")
    written = 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if limit is not None and written >= limit:
            break
        if not line.strip():
            continue
        row = json.loads(line)
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if question and answer:
            writer.add(f"Soru: {question}\nCevap: {_clean_gsm8k_answer(answer)}")
            written += 1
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


HISTORY_KEYWORDS = {
    "tr": ["tarih", "savaş", "imparatorluk", "osmanlı", "cumhuriyetin kuruluş", "yüzyıl", "dönem", "krallık", "fetih", "antlaşma"],
    "en": ["history", "war", "empire", "century", "kingdom", "battle", "treaty", "ancient", "dynasty"],
}
CULTURE_KEYWORDS = {
    "tr": ["edebiyat", "roman", "şiir", "sanat", "müzik", "sinema", "tiyatro", "gelenek", "halk", "ressam", "yazar"],
    "en": ["literature", "novel", "poetry", "art", "music", "film", "theatre", "theater", "tradition", "painter", "writer"],
}


def contains_keyword(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(keyword in lowered for keyword in keywords)


def _text_field(row: dict) -> str:
    for key in ("text", "content"):
        if key in row and row[key]:
            return str(row[key])
    for value in row.values():
        if isinstance(value, str) and value:
            return value
    return ""


def download_openwebtext2(
    writer: ShardWriter,
    limit: int | None,
    keywords: list[str] | None = None,
    skip: int = 0,
) -> None:
    """OpenWebText2 tar'ini dogrudan akisla okur (her uye zstd'li JSONL parcasi).

    datasets/tar streaming katmani uye hizasini bozabildigi icin urllib+tarfile
    ile sirayla okunur; limit dolunca baglanti kapatilir (tam tar inmez).
    """
    import io
    import json
    import tarfile
    import urllib.request

    import zstandard as zstd

    url = (
        "https://huggingface.co/datasets/segyges/OpenWebText2/"
        "resolve/main/openwebtext2.jsonl.zst.tar"
    )
    request = urllib.request.Request(url)
    try:
        from huggingface_hub import HfApi

        token = HfApi().token
        if token:
            request.add_header("Authorization", f"Bearer {token}")
    except Exception:
        pass
    written_start = writer.total_records
    skipped = 0
    decompressor = zstd.ZstdDecompressor()
    with urllib.request.urlopen(request) as response:
        with tarfile.open(fileobj=response, mode="r|*") as tar:
            for member in tar:
                if limit is not None and writer.total_records - written_start >= limit:
                    break
                if not member.isfile():
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                raw = extracted.read()
                try:
                    data = decompressor.stream_reader(io.BytesIO(raw)).read()
                except Exception:
                    continue
                for line in data.splitlines():
                    if not line.strip():
                        continue
                    try:
                        text = str(json.loads(line).get("text", ""))
                    except Exception:
                        continue
                    if keywords is not None and not contains_keyword(text, keywords):
                        continue
                    if skipped < skip:
                        skipped += 1
                        continue
                    if text.strip():
                        writer.add(text)
                    if limit is not None and writer.total_records - written_start >= limit:
                        break
    writer.flush()


def download_wikipedia(writer: ShardWriter, lang: str, limit: int | None, keywords: list[str] | None = None) -> None:
    dataset = _load("wikimedia/wikipedia", f"20231101.{lang}", streaming=True)
    written_start = writer.total_records
    for row in dataset:
        if limit is not None and writer.total_records - written_start >= limit:
            break
        text = _text_field(row)
        if keywords is not None and not (
            contains_keyword(str(row.get("title", "")), keywords)
            or contains_keyword(text[:2000], keywords)
        ):
            continue
        if text.strip():
            writer.add(text)
    writer.flush()


def _load_fine_news_tr_streaming():
    # Dil dizinli parquet'leri dogrudan secmek tum dillerde taramaktan hizlidir.
    try:
        from datasets import load_dataset

        return load_dataset(
            "parquet",
            data_files="https://huggingface.co/datasets/ksolovev/fine-news/resolve/main/data/*/tur_Latn/*.parquet",
            split="train",
            streaming=True,
        )
    except Exception:
        return _load("ksolovev/fine-news", streaming=True)


def download_fine_news_tr(writer: ShardWriter, limit: int | None, keywords: list[str] | None = None) -> None:
    dataset = _load_fine_news_tr_streaming()
    written_start = writer.total_records
    for row in dataset:
        metadata = row.get("metadata") or {}
        lang = str(metadata.get("language_short", "")).lower()
        lang3 = str(metadata.get("language_iso639_3", "")).lower()
        if lang != "tr" and lang3 != "tur":
            continue
        text = _text_field(row)
        if keywords is not None and not contains_keyword(text, keywords):
            continue
        if text.strip():
            writer.add(text)
        if limit is not None and writer.total_records - written_start >= limit:
            break
    writer.flush()


def download_fine_news_tr_bulk(writer: ShardWriter, limit: int | None) -> None:
    """TR parquet dosyalarini karistirip ornekleme ile toplu indirme (zaman yaniligini onler)."""
    if limit is None:
        raise SystemExit("Fine-News toplu indirme icin --limit gerekli (tamami cok buyuk)")
    import random

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = [
        f for f in HfApi().list_repo_files("ksolovev/fine-news", repo_type="dataset")
        if "/tur_Latn/" in f and f.endswith(".parquet")
    ]
    files.sort()
    random.Random(42).shuffle(files)
    print(f"Fine-News TR parquet dosya sayisi: {len(files)}")
    written_start = writer.total_records
    for repo_file in files:
        if writer.total_records - written_start >= limit:
            break
        try:
            local = hf_hub_download(
                "ksolovev/fine-news", repo_file, repo_type="dataset"
            )
            parquet_file = pq.ParquetFile(local)
            for batch in parquet_file.iter_batches(batch_size=1024, columns=["text"]):
                for text in batch.column(0).to_pylist():
                    if text and str(text).strip():
                        writer.add(str(text))
                    if writer.total_records - written_start >= limit:
                        break
                if writer.total_records - written_start >= limit:
                    break
        except Exception as error:
            print(f"  atlandi ({repo_file}): {error}", file=sys.stderr)
            continue
    writer.flush()


def download_the_stack(writer: ShardWriter, limit: int | None) -> None:
    """The Stack Python orneklemesi: dogrudan data/python parquet'leri.

    Tek 'default' config var; dil dosya yolunda (data/python/...). Dosyalar
    deterministik karistirilarak sirayla okunur; her satirin repo lisans alani
    izin-veren (MIT/Apache/BSD) degilse atlanir. Tam havuz indirilmez.
    """
    import random

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    try:
        files = [
            f for f in HfApi().list_repo_files("bigcode/the-stack", repo_type="dataset")
            if f.startswith("data/python/") and f.endswith(".parquet")
        ]
    except Exception as error:
        raise SystemExit(
            "The Stack kapili erisim: HF sayfasinda sartlari kabul edip token "
            f"ortamini hazirlayin (hata: {error})"
        ) from error
    files.sort()
    random.Random(42).shuffle(files)
    print(f"The Stack python parquet dosya sayisi: {len(files)}")
    written_start = writer.total_records
    for repo_file in files:
        if limit is not None and writer.total_records - written_start >= limit:
            break
        try:
            local = hf_hub_download("bigcode/the-stack", repo_file, repo_type="dataset")
            parquet_file = pq.ParquetFile(local)
            columns = [
                name for name in ("content", "max_stars_repo_licenses", "license")
                if name in parquet_file.schema_arrow.names
            ]
            for batch in parquet_file.iter_batches(batch_size=512, columns=columns):
                rows = batch.to_pylist()
                for row in rows:
                    lic = str(
                        row.get("max_stars_repo_licenses") or row.get("license") or ""
                    ).upper()
                    if lic and not any(tag in lic for tag in ("MIT", "APACHE", "BSD")):
                        continue
                    text = _text_field(row)
                    if text.strip():
                        writer.add(text)
                    if limit is not None and writer.total_records - written_start >= limit:
                        break
                if limit is not None and writer.total_records - written_start >= limit:
                    break
        except Exception as error:
            print(f"  atlandi ({repo_file}): {error}", file=sys.stderr)
            continue
    writer.flush()


def download_tr_general(writer: ShardWriter, limit: int | None) -> None:
    # Butce bolusumu: Wikipedia-TR bel kemigi (limitin %70'i), Fine-News TR
    # haberleri kalan; cumle derlemi (yapay metin uyarili) yalnizca limitli
    # kosuda ve acik kalirsa. Limitsiz kosu yalniz Wikipedia-TR indirir.
    if limit is None:
        download_wikipedia(writer, "tr", None)
        return
    download_wikipedia(writer, "tr", int(limit * 0.7))
    remaining = _remaining(writer, limit)
    if remaining and remaining > 0:
        download_fine_news_tr(writer, remaining)
    remaining = _remaining(writer, limit)
    if remaining and remaining > 0:
        download_turkish_sentences(writer, remaining)


def download_en_general(writer: ShardWriter, limit: int | None, skip: int = 0) -> None:
    download_openwebtext2(writer, limit, skip=skip)
    remaining = _remaining(writer, limit)
    if remaining is None or remaining > 0:
        download_wikipedia(writer, "en", remaining)


def download_tr_history(writer: ShardWriter, limit: int | None) -> None:
    download_wikipedia(writer, "tr", limit, keywords=HISTORY_KEYWORDS["tr"])
    remaining = _remaining(writer, limit)
    if remaining is None or remaining > 0:
        download_fine_news_tr(writer, remaining, keywords=HISTORY_KEYWORDS["tr"])


def download_en_history(writer: ShardWriter, limit: int | None) -> None:
    download_openwebtext2(writer, limit, keywords=HISTORY_KEYWORDS["en"])


def download_tr_culture(writer: ShardWriter, limit: int | None) -> None:
    download_wikipedia(writer, "tr", limit, keywords=CULTURE_KEYWORDS["tr"])
    remaining = _remaining(writer, limit)
    if remaining is None or remaining > 0:
        download_fine_news_tr(writer, remaining, keywords=CULTURE_KEYWORDS["tr"])


def download_en_culture(writer: ShardWriter, limit: int | None) -> None:
    download_openwebtext2(writer, limit, keywords=CULTURE_KEYWORDS["en"])


# (dil, kategori) -> (islev, aciklama). Kapali girdiler bilerek hata verir.
REGISTRY = {
    ("en", "math"): (download_en_math, "openai/gsm8k + EleutherAI/hendrycks_math (MIT)"),
    ("tr", "math"): (download_gsm8k_tr, "berhaan/Turkish-gsm8k (MIT)"),
    ("en", "code"): (download_the_stack, "bigcode/the-stack python (izin-veren icerik, kapili)"),
    ("en", "general"): (download_en_general, "OpenWebText2 (MIT) + Wikipedia EN (CC BY-SA)"),
    ("tr", "general"): (download_tr_general, "Wikipedia TR (CC BY-SA) + Fine-News TR (etiketsiz); cumleler yedek"),
    ("en", "history"): (download_en_history, "OpenWebText2 anahtar-kelimeli (MIT)"),
    ("tr", "history"): (download_tr_history, "Wikipedia TR + Fine-News TR anahtar-kelimeli"),
    ("en", "culture"): (download_en_culture, "OpenWebText2 anahtar-kelimeli (MIT)"),
    ("tr", "culture"): (download_tr_culture, "Wikipedia TR + Fine-News TR anahtar-kelimeli"),
}

PENDING = {
    ("tr", "code"): "ayri TR kod kaynagi yok; kod en/code altinda toplanir, TR esitligi genelden tutturulur (bkz. corpus-plan.md)",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="MIT'li HF derlem indirici (TR/EN kategorili).")
    parser.add_argument("--lang", choices=("tr", "en", "all"), default="all")
    parser.add_argument("--category", choices=("code", "math", "history", "culture", "general"))
    parser.add_argument("--out-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--limit", type=int, help="veri seti basina kayit siniri (smoke icin)")
    parser.add_argument("--skip", type=int, default=0,
                        help="OWT2: akisin basindan atlanacak belge sayisi (devam ettirme)")
    parser.add_argument("--source", choices=("all", "wiki", "finenews", "gold"), default="all")
    args = parser.parse_args()

    langs = ("tr", "en") if args.lang == "all" else (args.lang,)
    categories = (
        (args.category,) if args.category else ("code", "math", "history", "culture", "general")
    )
    for lang in langs:
        for category in categories:
            key = (lang, category)
            writer = ShardWriter(args.out_root / lang / category)
            if lang == "tr" and category == "general" and args.source == "finenews":
                print("[tr/general-news] Fine-News TR toplu ornekleme indiriliyor...")
                news_writer = ShardWriter(args.out_root / lang / "general-news")
                download_fine_news_tr_bulk(news_writer, args.limit)
                print(f"  yazilan kayit: {news_writer.total_records}")
            elif lang == "tr" and category == "general" and args.source == "wiki":
                print("[tr/general] Wikipedia TR indiriliyor...")
                download_wikipedia(writer, "tr", args.limit)
                writer.flush()
                print(f"  yazilan kayit: {writer.total_records}")
            elif lang == "tr" and category == "math" and args.source == "gold":
                gold_writer = ShardWriter(args.out_root / lang / "mathgold")
                download_gsm8k_tr_gold(gold_writer, args.limit)
                print(f"  yazilan kayit: {gold_writer.total_records}")
            elif key in REGISTRY:
                func, label = REGISTRY[key]
                print(f"[{lang}/{category}] {label} indiriliyor...")
                if key == ("en", "general") and args.skip:
                    download_en_general(writer, args.limit, skip=args.skip)
                else:
                    func(writer, args.limit)
                print(f"  yazilan kayit: {writer.total_records}")
            else:
                reason = PENDING.get(key, "aday yok")
                print(f"[{lang}/{category}] ATLANDI: {reason}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
