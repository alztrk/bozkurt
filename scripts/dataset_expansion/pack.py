"""Sentetik uretimi BTID shard'larina + manifest'e paketler (atomik, resume'lu).

Cikti duzeni (staging; mevcut corpus'a dogrudan yazmaz):
  <out>/tokenized/<lang>/<staging_category>/shard_NNNNN.btok   (train/train)
  <out>/eval/tokenized/<lang>/<staging_category>/shard_NNNNN.btok
  <out>/manifest.csv          (tum dokumanlar; split kolonu ile)
  <out>/summary.json

Staging kategorisi mevcut (dil,kategori) katmanlariyla uyumludur
(math/code/general) - subset.py'nin CATEGORY_SHARES'i bozulmaz. Ince
kategori (logic/science/...) yalniz manifest'te tutulur; tokenlar birden
fazla kategoriye sayilmaz.

Kullanim:
  python scripts/dataset_expansion/pack.py --out <dir> --count-per-lang 50000 \
      --vocab <tokenizer_16k_v2.vocab> [--seed 20261215] [--resume]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dataset_expansion.generators import (  # noqa: E402
    GENERATORS, category_of, generate_one, holdout_key, is_holdout, skeleton,
)

HEADER = struct.Struct("<4sHHIQ")
HEADER_SIZE = HEADER.size
MAX_SKELETON_PER_KEY = 6

# Kategori bazli kabul esikleri (bayt, kelime): bilimsel formül ve kod
# sorulari kisa olabilir; kavram anlatimi orta; matematik/mantik uzun cozumlu.
CATEGORY_LIMITS = {
    "science": (110, 15),
    "code": (110, 15),
    "dialogue": (110, 15),
    "instruction": (110, 18),
    "concept": (180, 22),
    "math": (180, 25),
    "logic": (180, 25),
}
# Kategori bazli iskelet (near-dup) siniri: formul/alistirma ailelerinde
# parametre varyasyonu egitimin ozudur (skaler yuksek), anlatimda dusuk.
CATEGORY_SKELETON_CAPS = {
    "science": 5000, "code": 5000, "dialogue": 10000,
    "concept": 300, "instruction": 1000, "math": 6, "logic": 6,
}


def norm_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _find_hash_scan() -> Path | None:
    """Rust hash_scan binary'si (varsa) - Python taramasiyla ayni hash'leri uretir."""
    for name in ("hash_scan.exe", "hash_scan"):
        candidate = ROOT / "native" / "target" / "release" / name
        if candidate.exists():
            return candidate
    return None


def scan_existing_hashes(directory: Path | None, cache_dir: Path | None = None) -> set[str]:
    """Mevcut metin shard'larindaki kayitlarin normalize hash'leri.

    Rust `hash_scan` varsa sonuc diske onbelleklenir (dizin mtime'i ile
    gecersizlesir) ve sonraki kosularda aninda yuklenir; yoksa Python'a duser.
    """
    hashes: set[str] = set()
    if directory is None or not directory.is_dir():
        return hashes
    exe = _find_hash_scan()
    if exe is not None:
        cache_root = cache_dir or (ROOT / "data" / "dataset_expansion" / "dedup_cache")
        slug = re.sub(r"[^A-Za-z0-9]+", "_", str(directory.resolve()))[-120:]
        cache = cache_root / f"{slug}.txt"
        newest = max((p.stat().st_mtime for p in directory.rglob("*.txt")), default=0.0)
        fresh = cache.exists() and cache.stat().st_mtime >= newest
        if not fresh:
            cache_root.mkdir(parents=True, exist_ok=True)
            # Paralel worker'lar ayni onbellegi yazmasin: tek yazici, digerleri bekler.
            import os as _os
            import subprocess as _sp
            import time as _time

            lock = cache.with_name(cache.name + ".lock")
            while True:
                try:
                    fd = _os.open(lock, _os.O_CREAT | _os.O_EXCL | _os.O_WRONLY)
                except FileExistsError:
                    # Baska bir surec yaziyor: hazir olmasini bekle (en fazla 30 dk).
                    for _ in range(1800):
                        if cache.exists() and cache.stat().st_mtime >= newest:
                            break
                        _time.sleep(1)
                    else:
                        raise SystemExit(f"dedup onbellegi zaman asimi: {cache}")
                    break
                else:
                    _os.close(fd)
                    try:
                        if not (cache.exists() and cache.stat().st_mtime >= newest):
                            tmp = cache.with_name(cache.name + f".tmp-{_os.getpid()}")
                            _sp.run([str(exe), str(tmp), "--union", str(directory)],
                                    check=True, stdout=_sp.DEVNULL)
                            _os.replace(tmp, cache)
                    finally:
                        try:
                            lock.unlink()
                        except OSError:
                            pass
                    break
        with open(cache, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    hashes.add(line)
        return hashes
    for path in sorted(directory.rglob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for record in text.split("\n\n"):
            if record.strip():
                hashes.add(norm_hash(record))
    return hashes


class ShardWriter:
    def __init__(self, directory: Path, vocab_size: int, fingerprint: int, max_tokens: int = 2_000_000):
        self.directory = directory
        self.vocab_size = vocab_size
        self.fingerprint = fingerprint
        self.max_tokens = max_tokens
        self.index = 0
        self.buffer: list[int] = []
        self.doc_spans: list[tuple[int, int]] = []  # (doc_no_in_shard, token_len_with_bos_eos)
        self.tokens = 0
        self.docs = 0

    def add(self, token_ids: list[int]) -> tuple[str, int]:
        shard_name = f"shard_{self.index:05d}.btok"
        self.buffer.extend(token_ids)
        self.tokens += len(token_ids)
        self.docs += 1
        rec_no = len(self.doc_spans) + 1
        self.doc_spans.append((rec_no, len(token_ids)))
        return shard_name, rec_no

    def maybe_flush(self) -> None:
        if self.tokens >= self.max_tokens and self.buffer:
            self._flush()

    def _flush(self) -> None:
        if not self.buffer:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        final = self.directory / f"shard_{self.index:05d}.btok"
        tmp = final.with_suffix(".btok.tmp")
        # uint16 little-endian govde
        import array
        arr = array.array("H", self.buffer)
        if sys.byteorder == "big":
            arr.byteswap()
        header = HEADER.pack(b"BTID", 2, 0, self.vocab_size, self.fingerprint)
        with open(tmp, "wb") as fh:
            fh.write(header)
            fh.write(arr.tobytes())
        tmp.replace(final)  # atomik ad degistirme
        self.index += 1
        self.buffer = []
        self.doc_spans = []
        self.tokens = 0

    def flush(self) -> None:
        self._flush()

    @property
    def next_index(self) -> int:
        return self.index


class BinaryShardWriter:
    """Doküman başına uzunluk-önekli ikili shard yazar (Rust `encode_docs` için).

    Bicim: [u32 LE bayt uzunlugu][UTF-8 metin] tekrari. Bos satir ayiricisi
    kullanilmadigindan cok paragrafli dokumanlar bolunmez. `add` arayuzu
    ShardWriter ile aynidir: (mantiksal shard adi, kayit no) dondurur.
    """

    def __init__(self, directory: Path, max_bytes: int = 4 * 1024 * 1024):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        idxs = [int(m.group(1)) for p in directory.glob("shard_*.bin")
                if (m := re.search(r"(\d+)", p.stem))]
        self.index = (max(idxs) + 1) if idxs else 0
        self.max_bytes = max_bytes
        self.buf = bytearray()
        self.records = 0

    def add(self, text: str) -> tuple[str, int]:
        data = text.encode("utf-8")
        self.buf += struct.pack("<I", len(data))
        self.buf += data
        self.records += 1
        return f"shard_{self.index:05d}.btok", self.records

    def maybe_flush(self) -> None:
        if len(self.buf) >= self.max_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        path = self.directory / f"shard_{self.index:05d}.bin"
        tmp = path.with_suffix(".bin.tmp")
        tmp.write_bytes(bytes(self.buf))
        tmp.replace(path)
        self.index += 1
        self.buf = bytearray()
        self.records = 0


def _native_bin(name: str) -> Path | None:
    for candidate_name in (name + ".exe", name):
        candidate = ROOT / "native" / "target" / "release" / candidate_name
        if candidate.exists():
            return candidate
    return None


MANIFEST_FIELDS = ["doc_hash", "split", "lang", "category", "staging_category", "subcategory",
                   "family", "variant", "difficulty", "fmt", "source", "chars", "tokens", "shard", "record"]


def _write_manifest(rows, manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    tmp.replace(manifest_path)


def load_vocab(vocab_path: Path):
    from bozkurt.dataset.vocab import Vocab, fnv1a64
    vocab = Vocab.load(vocab_path)
    return vocab, fnv1a64(vocab_path.read_bytes())


def _finalize_rust_tokenize(out: Path, rows: list[dict],
                            text_dirs: dict[tuple[str, str, str], Path],
                            vocab_path: Path) -> dict[str, int]:
    """Metin shard'larini Rust tokenizer ile BTID'e cevirir ve kayit basina
    token sayilarini manifest satirlarina isler. Toplamlari dondurur."""
    import subprocess as _sp

    encoder = _native_bin("encode_docs")
    if encoder is None:
        raise SystemExit("rust-tokenize icin native encode_docs gerekli")
    counts_by_dir: dict[tuple[str, str, str], dict[tuple[str, int], int]] = {}
    for (split, lang, staging), tdir in sorted(text_dirs.items()):
        bdir = out / ("eval" if split == "eval" else "tokenized") / lang / staging
        bdir.mkdir(parents=True, exist_ok=True)
        counts: dict[tuple[str, int], int] = {}
        for bin_path in sorted(tdir.glob("*.bin")):
            stem = bin_path.stem
            csvp = tdir / f"{stem}.counts.csv"
            _sp.run([str(encoder), str(vocab_path), str(bin_path),
                     str(bdir / f"{stem}.btok"), str(csvp)], check=True)
            with open(csvp, encoding="utf-8") as fh:
                for rec in csv.reader(fh):
                    counts[(stem, int(rec[0]))] = int(rec[1])
        counts_by_dir[(split, lang, staging)] = counts
    totals: dict[str, int] = {}
    for row in rows:
        key = (row["split"], row["lang"], row["staging_category"])
        stem = Path(row["shard"].split("/", 1)[1]).stem
        row["tokens"] = counts_by_dir[key][(stem, int(row["record"]))]
        totals[row["lang"]] = totals.get(row["lang"], 0) + row["tokens"]
    return totals


def generate_pack(out: Path, vocab_path: Path, count_per_lang: int, seed: int,
                  langs=("tr", "en"), min_bytes: int = 180, min_words: int = 25,
                  resume: bool = False, dedup_dirs: dict[str, Path] | None = None,
                  only_categories: tuple[str, ...] | None = None,
                  skeleton_cap: int | None = None,
                  quotas: dict[str, int] | None = None,
                  uniform_limits: bool = False,
                  rust_tokenize: bool = False) -> dict:
    if rust_tokenize and resume:
        raise ValueError("rust-tokenize resume ile birlikte desteklenmiyor")
    vocab, fingerprint = load_vocab(vocab_path)
    manifest_path = out / "manifest.csv"
    existing_hashes: set[str] = set()
    existing_rows: list[dict] = []
    done_per_lang: dict[str, int] = {l: 0 for l in langs}
    if resume and manifest_path.exists():
        with open(manifest_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                existing_rows.append(row)
                existing_hashes.add(row["doc_hash"])
                done_per_lang[row["lang"]] = done_per_lang.get(row["lang"], 0) + 1
        print(f"resume: mevcut {len(existing_rows)} kayit yuklendi {done_per_lang}")
    for lang in langs:
        if dedup_dirs and lang in dedup_dirs:
            extra = scan_existing_hashes(dedup_dirs[lang])
            print(f"dedup karsilastirma {lang}: {len(extra)} mevcut hash")
            existing_hashes |= extra

    writers: dict[tuple[str, str, str], ShardWriter | BinaryShardWriter] = {}
    text_dirs: dict[tuple[str, str, str], Path] = {}
    skeleton_counts: dict[str, int] = {}
    total_tokens = {l: 0 for l in langs}
    total_docs = {l: 0 for l in langs}
    attempts = {l: 0 for l in langs}

    def writer_for(lang, staging, split):
        key = (lang, staging, split)
        if key not in writers:
            if rust_tokenize:
                # Ara metin: text/ (train) veya eval_text/ (eval)
                base = out / ("eval_text" if split == "eval" else "text") / lang / staging
                text_dirs[(split, lang, staging)] = base
                writers[key] = BinaryShardWriter(base)
                return writers[key]
            base = out / ("eval" if split == "eval" else "tokenized") / lang / staging
            # resume: mevcut BTID index'inden devam (dosya ezme yok)
            start = 0
            if base.is_dir():
                idxs = []
                for p in base.glob("shard_*.btok"):
                    m = re.search(r"(\d+)", p.stem)
                    if m:
                        idxs.append(int(m.group(1)))
                start = (max(idxs) + 1) if idxs else 0
            w = ShardWriter(base, vocab.total_size, fingerprint)
            w.index = start
            writers[key] = w
        return writers[key]

    new_rows: list[dict] = []
    seen: set[str] = set(existing_hashes)
    rejection_stats: dict[str, int] = {}
    accepted_by_cat: dict[str, dict[str, int]] = {l: {} for l in langs}

    def _rej(key: str) -> None:
        rejection_stats[key] = rejection_stats.get(key, 0) + 1

    for lang in langs:
        rng = random.Random(seed + (0 if lang == "tr" else 1000003))
        accepted = 0
        generated_total = 0
        # resume'da ayni deterministik sirayi yeniden kurup done kadarini atla
        skip = done_per_lang.get(lang, 0)
        skipped = 0
        while accepted < count_per_lang:
            attempts[lang] += 1
            limit_mult = 250 if only_categories else 40
            if attempts[lang] > count_per_lang * limit_mult + skip * 40 + 10000:
                print(f"UYARI {lang}: deneme limiti doldu; kismi kabulle devam "
                      f"({accepted}/{count_per_lang}, kategoriler: {accepted_by_cat[lang]})")
                break
            # Kota farkindalikli secim: dolu kategorinin uretecleri secilmez.
            if quotas:
                all_cats = {category_of(g) for g in GENERATORS}
                allowed = {c for c in all_cats
                           if c not in quotas or accepted_by_cat[lang].get(c, 0) < quotas[c]}
                if not allowed:
                    print(f"{lang}: tum kotalar doldu ({accepted} dokuman)", flush=True)
                    break
            else:
                allowed = set(only_categories) if only_categories else None
            ex = generate_one(rng, lang, allowed)
            if only_categories and ex.category not in only_categories:
                _rej("category_filtered"); continue
            if quotas and ex.category in quotas and \
                    accepted_by_cat[lang].get(ex.category, 0) >= quotas[ex.category]:
                _rej("quota_full"); continue
            lim_b, lim_w = (min_bytes, min_words) if uniform_limits else \
                CATEGORY_LIMITS.get(ex.category, (min_bytes, min_words))
            b = len(ex.text.encode("utf-8"))
            if b < lim_b or len(ex.text.split()) < lim_w:
                _rej(f"too_short:{ex.category}"); continue
            h = norm_hash(ex.text)
            if h in seen:
                _rej("duplicate"); continue
            cap = skeleton_cap if skeleton_cap is not None else \
                CATEGORY_SKELETON_CAPS.get(ex.category, MAX_SKELETON_PER_KEY)
            sk = skeleton(ex.text)
            if skeleton_counts.get(sk, 0) >= cap:
                _rej(f"skeleton_cap:{ex.category}"); continue
            generated_total += 1
            if skipped < skip:
                skipped += 1
                seen.add(h)
                skeleton_counts[sk] = skeleton_counts.get(sk, 0) + 1
                continue
            seen.add(h)
            skeleton_counts[sk] = skeleton_counts.get(sk, 0) + 1
            split = "eval" if is_holdout(holdout_key(ex)) else "train"
            w = writer_for(lang, ex.staging_category, split)
            if rust_tokenize:
                shard_name, rec_no = w.add(ex.text)
                n_tokens = 0
            else:
                token_ids = vocab.encode_document(ex.text)
                assert token_ids[0] == 256 and token_ids[-1] == 257
                shard_name, rec_no = w.add(token_ids)
                n_tokens = len(token_ids)
            w.maybe_flush()
            new_rows.append({
                "doc_hash": h, "split": split, "lang": lang,
                "category": ex.category, "staging_category": ex.staging_category,
                "subcategory": ex.subcategory, "family": ex.family, "variant": ex.variant,
                "difficulty": ex.difficulty, "fmt": ex.fmt, "source": ex.source,
                "chars": len(ex.text), "tokens": n_tokens,
                "shard": f"{ex.staging_category}/{shard_name}", "record": rec_no,
            })
            total_tokens[lang] += n_tokens
            total_docs[lang] += 1
            accepted_by_cat[lang][ex.category] = accepted_by_cat[lang].get(ex.category, 0) + 1
            accepted += 1
            if len(new_rows) % 10000 == 0:
                # periyodik flush: shard'lar once, manifest sonra (crash-guvenli)
                for _w in writers.values():
                    _w.flush()
                _write_manifest(existing_rows + new_rows, manifest_path)
        print(f"{lang}: yeni {accepted} dokuman, {total_tokens[lang]:,} token")

    for w in writers.values():
        w.flush()
    if rust_tokenize:
        total_tokens = _finalize_rust_tokenize(out, new_rows, text_dirs, vocab_path)

    all_rows = existing_rows + new_rows
    _write_manifest(all_rows, manifest_path)

    summary_by: dict[str, dict] = {}
    for row in all_rows:
        key = f"{row['split']}/{row['lang']}/{row['category']}"
        s = summary_by.setdefault(key, {"docs": 0, "tokens": 0})
        s["docs"] += 1; s["tokens"] += int(row["tokens"])
    summary = {
        "source": "synthetic_programmatic_v1",
        "seed": seed,
        "count_per_lang_target_new": count_per_lang,
        "attempts": attempts,
        "tokens_new": total_tokens,
        "docs_new": total_docs,
        "tokens_total_manifest": sum(int(r["tokens"]) for r in all_rows),
        "docs_total_manifest": len(all_rows),
        "by_split_lang_category": summary_by,
        "vocab_size": vocab.total_size,
        "vocab_fingerprint": fingerprint,
        "min_bytes": min_bytes, "min_words": min_words,
        "uniform_limits": uniform_limits,
        "category_limits": CATEGORY_LIMITS if not uniform_limits else {},
        "skeleton_cap": skeleton_cap if skeleton_cap is not None else CATEGORY_SKELETON_CAPS,
        "quotas_per_lang": quotas or {},
        "accepted_by_category": accepted_by_cat,
        "rejection_stats": rejection_stats,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Programatik sentetik veri -> BTID pack")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=ROOT / "data" / "tokenizer_16k_v2.vocab")
    ap.add_argument("--count-per-lang", type=int, required=True)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--langs", nargs="+", choices=("tr", "en"), default=("tr", "en"))
    ap.add_argument("--min-bytes", type=int, default=180)
    ap.add_argument("--min-words", type=int, default=25)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dedup-math-dir", type=Path, help="ornegin data/filtered/<dil>/math (dil bazinda: --dedup-math-dir-tr/en)")
    ap.add_argument("--dedup-math-tr", type=Path, default=None)
    ap.add_argument("--dedup-math-en", type=Path, default=None)
    ap.add_argument("--only-categories", nargs="+", default=None,
                    help="yalniz bu ince kategoriler (or. science code concept dialogue)")
    ap.add_argument("--skeleton-cap", type=int, default=None,
                    help="tum kategorilerde tek sinir; verilmezse kategori haritasi")
    ap.add_argument("--quota", action="append", default=[],
                    help="kategori=kota (dil basina), or. --quota math=100000 (tekrarlanabilir)")
    ap.add_argument("--uniform-limits", action="store_true",
                    help="kategori esiklerini yok say, --min-bytes/--min-words her yerde")
    ap.add_argument("--rust-tokenize", action="store_true",
                    help="metni Rust tokenizer ile kodla (hizli; resume desteklemez)")
    args = ap.parse_args()

    dedup_dirs = {}
    if args.dedup_math_tr:
        dedup_dirs["tr"] = args.dedup_math_tr
    if args.dedup_math_en:
        dedup_dirs["en"] = args.dedup_math_en

    if not args.vocab.exists():
        raise SystemExit(f"vocab bulunamadi: {args.vocab}")
    quotas = {}
    for q in args.quota:
        k, _, v = q.partition("=")
        quotas[k.strip()] = int(v)
    summary = generate_pack(args.out, args.vocab, args.count_per_lang, args.seed,
                            tuple(args.langs), args.min_bytes, args.min_words,
                            args.resume, dedup_dirs or None,
                            tuple(args.only_categories) if args.only_categories else None,
                            args.skeleton_cap, quotas or None, args.uniform_limits, args.rust_tokenize)
    print(json.dumps(summary["tokens_new"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



