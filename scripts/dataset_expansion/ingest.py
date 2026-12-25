"""Birlesik Hugging Face veri ingest'i (metin, matematik, SFT, cok-tur).

Tek giris noktasi; eski `ingest_hf_text/finemath/openwebmath/tr_numina`
betiklerinin tum yeteneklerini kapsar:

- streaming (`datasets`), `--seed-skip` ile atlama
- dil (`--lang-field/--lang`), skor (`--score-column/--min-score`,
  `--max-score-column/--max-score`), deger (`--match-column/--match-values`),
  zorunlu alan (`--require alan=deger`, tekrarlanabilir) filtreleri
- metin secimi: `--text-column`, `--instruction-column/--input-column/
  --output-column`, `--messages-column` (cok-tur) veya `--render-template`
- kalite kapisi (`--min-chars/--max-chars/--min-words/--min-alpha`)
- exact dedup: kosu icinde + `--dedup-dirs` (metin) + `--dedup-meta`
  (ingest_meta.json hash'leri)
- %5 holdout (eval) ayrimi, `--classify` ile history/culture/general yonlendirme
- uzunluk-onekli ikili kayitlar + Rust `encode_docs` ile BTID ve kayit basina sayim
- resume (`state.json`), disk guard (15GB), atomik yazim

Kullanim ornekleri:
  python scripts/dataset_expansion/ingest.py --out <dir> --dataset finemath \\
    --config finemath-3plus --lang en --max-docs 100000 \\
    --dedup-meta <dir>/ingest_meta.json --dedup-dirs data/filtered/en/math \\
    --tokenizer-bin <native>/tokenizer.exe --vocab data/tokenizer_16k_v2.vocab
  python scripts/dataset_expansion/ingest.py --out <dir> --dataset merve/turkish_instructions \\
    --lang tr --instruction-column talimat --output-column "çıktı" --min-chars 80 --min-words 8 ...
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dataset_expansion.pack import norm_hash, scan_existing_hashes  # noqa: E402

MIN_FREE_BYTES = 15 * 1024 ** 3


def load_env_file() -> None:
    """.env dosyasini ortama yukler (HF_TOKEN vb.); mevcut degiskenleri ezmez.

    Aranan yerler: repo koku ve calisma dizini. `.env` git'e girmez.
    """
    for candidate in (ROOT / ".env", Path.cwd() / ".env"):
        if not candidate.exists():
            continue
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            value = value.strip().strip('"').strip("'")
            if not value:
                continue  # bos deger gercek bir ortam degiskenini golgelemesin
            os.environ.setdefault(key.strip(), value)


load_env_file()
BANNED = ["gsm8k", "hendrycks", "math-500", "math500", "minerva_math",
          "svamp", "mathqa", "putnam bench", "aime 202", "amc 202"]


# ------------------------------------------------------------------ kalite

def quality_text(text: str, min_chars: int, max_chars: int, min_words: int,
                 min_alpha: float = 0.45) -> tuple[bool, str]:
    if len(text) < min_chars:
        return False, "too_short"
    if len(text) > max_chars:
        return False, "too_large"
    if len(text.split()) < min_words:
        return False, "too_few_words"
        # Harf orani: map(str.isalpha) uretec dongusunden ~2,1x hizli (olculdu).
    alpha = sum(map(str.isalpha, text)) / max(1, len(text))
    if alpha < min_alpha:
        return False, "low_alpha"
    lines = [line for line in text.splitlines() if line.strip()]
    if lines and len(set(lines)) / len(lines) < 0.5:
        return False, "repeated_lines"
    low = text.lower()
    if any(b in low for b in BANNED):
        return False, "benchmark_marker"
    if "\x00" in text or "\ufffd" in text:
        return False, "encoding"
    return True, "ok"


# ------------------------------------------------------------------ yazim

class BinaryShardWriter:
    """Uzunluk-onekli ikili shard yazari: [u32 LE uzunluk][UTF-8 metin]."""

    def __init__(self, directory: Path, max_bytes: int = 4 * 1024 * 1024):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        idxs = [int(m.group(1)) for p in directory.glob("shard_*.bin")
                if (m := re.search(r"(\d+)", p.stem))]
        self.index = (max(idxs) + 1) if idxs else 0
        self.max_bytes = max_bytes
        self.buf = bytearray()

    def add(self, text: str) -> int:
        data = text.encode("utf-8")
        self.buf += struct.pack("<I", len(data))
        self.buf += data
        return self.index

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


def parquet_rows(args):
    """HF parquet dosyalarini paralel indirip pyarrow batch'leriyle satir uretir.

    `datasets` streaming satir basina ~0,4 ms donusum yaparken pyarrow
    273K satir/s okuyabiliyor (ölçüldü); boylece dar bogaz aga iner.
    """
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    files = [f for f in HfApi().list_repo_files(args.dataset, repo_type="dataset")
             if f.endswith(".parquet")]
    if args.config:
        files = [f for f in files if f.startswith(args.config + "/")]
    files.sort()
    if not files:
        raise SystemExit(f"parquet dosyasi bulunamadi: {args.dataset} {args.config or ''}")
    cache = os.environ.get("HF_HOME")
    columns = [c for c in (args.text_column, args.lang_field, args.score_column,
                          args.max_score_column, args.match_column, "source")
               + tuple(k for k, _ in (i.partition("=") for i in args.require)) if c]
    columns = sorted(set(columns)) or None
    from collections import deque

    window = max(1, args.prefetch_files)
    with ThreadPoolExecutor(max_workers=window) as pool:
        # Sinirli on-yukleme penceresi: tuketici durursa en fazla `window`
        # dosya indirilir (tum corpus kuyruga alinmaz).
        pending: deque = deque()
        next_index = 0
        i = -1
        while next_index < len(files) or pending:
            while len(pending) < window and next_index < len(files):
                pending.append(pool.submit(hf_hub_download, args.dataset,
                                           files[next_index], repo_type="dataset",
                                           cache_dir=cache))
                next_index += 1
            if not pending:
                break
            path = pending.popleft().result()
            i += 1
            parquet = pq.ParquetFile(path)
            use_cols = [c for c in (columns or parquet.schema_arrow.names)
                        if c in parquet.schema_arrow.names]
            for batch in parquet.iter_batches(batch_size=max(1, args.batch_rows), columns=use_cols):
                data = batch.to_pydict()
                keys = list(data.keys())
                for values in zip(*(data[k] for k in keys)):
                    yield dict(zip(keys, values))
            if args.delete_parquet:
                try:
                    os.remove(path)
                except OSError:
                    pass
            if (i + 1) % 25 == 0:
                print(f"  parquet {i + 1}/{len(files)} dosya", flush=True)


def find_native(name: str) -> Path | None:
    for candidate_name in (name + ".exe", name):
        candidate = ROOT / "native" / "target" / "release" / candidate_name
        if candidate.exists():
            return candidate
    return None


# ------------------------------------------------------------------ ana akis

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


def classify(text: str, lang: str) -> str:
    head = text[:4000]
    if contains_keyword(head, HISTORY_KEYWORDS.get(lang, [])):
        return "history"
    if contains_keyword(head, CULTURE_KEYWORDS.get(lang, [])):
        return "culture"
    return "general"


def render_row(row, args) -> str:
    if args.render_template:
        return args.render_template.format(**row).strip()
    if args.messages_column:
        msgs = row.get(args.messages_column)
        if isinstance(msgs, str):
            try:
                msgs = ast.literal_eval(msgs)
            except (ValueError, SyntaxError):
                msgs = []
        parts = []
        for m in msgs or []:
            role, content = m.get("role"), str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                parts.append(f"### Instruction:\n{content}")
            elif role == "assistant":
                parts.append(f"### Response:\n{content}")
            else:
                parts.append(content)
        return "\n\n".join(parts)
    if args.instruction_column:
        instr = str(row.get(args.instruction_column) or "").strip()
        inp = str(row.get(args.input_column) or "").strip() if args.input_column else ""
        outp = str(row.get(args.output_column) or "").strip() if args.output_column else ""
        if inp in ("None", "nan"):
            inp = ""
        return f"### Instruction:\n{instr}" + (f"\n\n{inp}" if inp else "") + \
               f"\n\n### Response:\n{outp}"
    return str(row.get(args.text_column) or "").strip()


def load_meta_hashes(paths) -> set[str]:
    """ingest_meta.json (docs_meta hash'leri) veya düz hash listesi (.txt) yükler."""
    hashes: set[str] = set()
    for meta_path in paths:
        if meta_path.suffix == ".json":
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            extra = {d["hash"] for d in meta.get("docs_meta") or [] if d.get("hash")}
        else:
            extra = {line.strip() for line in meta_path.read_text(encoding="utf-8").splitlines()
                     if line.strip()}
        hashes |= extra
        print(f"dedup meta {meta_path.name}: {len(extra):,} hash")
    return hashes


def main() -> int:
    ap = argparse.ArgumentParser(description="Birlesik HF veri ingest'i")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--lang", required=True, choices=("tr", "en"))
    ap.add_argument("--lang-field", default=None)
    ap.add_argument("--max-docs", type=int, required=True)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="bu kadar ham satir islendikten sonra dur (paralel dilimler icin)")
    ap.add_argument("--seed-skip", type=int, default=0)
    ap.add_argument("--batch-rows", type=int, default=256,
                    help="satirlari N'lik gruplar halinde iste (datasets satir basina donusum yukunu azaltir)")
    ap.add_argument("--engine", choices=("stream", "parquet"), default="stream",
                    help="parquet: dosyalari paralel indirip pyarrow ile oku (datasets'ten ~100x hizli)")
    ap.add_argument("--prefetch-files", type=int, default=4,
                    help="parquet motorunda eszamanli indirilecek dosya sayisi")
    ap.add_argument("--delete-parquet", action="store_true",
                    help="islenen parquet dosyasini HF onbelleginden sil (disk tasarrufu)")
    # metin secimi
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--instruction-column", default=None)
    ap.add_argument("--input-column", default=None)
    ap.add_argument("--output-column", default=None)
    ap.add_argument("--messages-column", default=None)
    ap.add_argument("--render-template", default=None,
                    help="satir alanlariyla Python format sablonu (or. '{problem}\\n\\nCozum: {solution}')")
    # filtreler
    ap.add_argument("--require", action="append", default=[],
                    help="alan=deger (tekrarlanabilir; or. problem_is_valid=Evet)")
    ap.add_argument("--score-column", default=None)
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument("--max-score-column", default=None)
    ap.add_argument("--max-score", type=float, default=None)
    ap.add_argument("--match-column", default=None)
    ap.add_argument("--match-values", nargs="*", default=None)
    # kalite
    ap.add_argument("--min-chars", type=int, default=500)
    ap.add_argument("--max-chars", type=int, default=60000)
    ap.add_argument("--min-words", type=int, default=60)
    ap.add_argument("--min-alpha", type=float, default=0.45)
    # dedup / cikti
    ap.add_argument("--dedup-dirs", nargs="*", type=Path, default=[])
    ap.add_argument("--dedup-meta", nargs="*", type=Path, default=[])
    ap.add_argument("--classify", action="store_true")
    ap.add_argument("--holdout-percent", type=float, default=5.0)
    ap.add_argument("--shard-records", type=int, default=2000)
    ap.add_argument("--tokenizer-bin", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    free = shutil.disk_usage(args.out.anchor or ".").free
    if free < MIN_FREE_BYTES:
        raise SystemExit(f"disk guard: {free/1e9:.1f}GB < 15GB")
    if not args.vocab.exists():
        raise SystemExit(f"vocab yok: {args.vocab}")
    encoder = find_native("encode_docs")
    if encoder is None:
        raise SystemExit("native encode_docs bulunamadi (cargo build --release)")

    state_path = args.out / "state.json"
    state = {"accepted": 0, "seen": 0, "rejected": {}, "by_source": {}}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"resume: kabul edilmis {state['accepted']} dokuman")

    forbidden: set[str] = set()
    for d in args.dedup_dirs:
        h = scan_existing_hashes(d)
        print(f"dedup {d}: {len(h):,} hash")
        forbidden |= h
    forbidden |= load_meta_hashes(args.dedup_meta)

    ds = None
    if args.engine == "stream":
        from datasets import load_dataset

        ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True) \
            if args.config else load_dataset(args.dataset, split=args.split, streaming=True)

    writers: dict[tuple[str, str], BinaryShardWriter] = {}
    seen: set[str] = set(forbidden)
    start_accepted = state["accepted"]
    target = start_accepted + args.max_docs
    requires = []
    for item in args.require:
        key, _, value = item.partition("=")
        requires.append((key.strip(), value.strip()))
    holdout_mod = max(1, int(round(100 / args.holdout_percent))) if args.holdout_percent > 0 else 0

    def rej(key: str) -> None:
        state["rejected"][key] = state["rejected"].get(key, 0) + 1

    def writer_for(lang: str, category: str, split: str) -> BinaryShardWriter:
        key = (category, split)
        if key not in writers:
            base = args.out / ("eval_text" if split == "eval" else "text") / lang / category
            writers[key] = BinaryShardWriter(base)
        return writers[key]

    if args.engine == "parquet":
        row_iter = parquet_rows(args)
    elif args.batch_rows > 1:
        def _rows():
            for batch in ds.batch(args.batch_rows):
                keys = list(batch.keys())
                for values in zip(*(batch[k] for k in keys)):
                    yield dict(zip(keys, values))
        row_iter = _rows()
    else:
        row_iter = ds

    accepted_hashes: list[str] = []
    skip = args.seed_skip
    raw_rows = 0
    for row in row_iter:
        if skip > 0:
            skip -= 1
            continue
        raw_rows += 1
        if args.max_rows and raw_rows > args.max_rows:
            break
        state["seen"] += 1
        if args.lang_field and row.get(args.lang_field) not in (None, args.lang):
            rej(f"lang:{row.get(args.lang_field)}")
            continue
        if any(str(row.get(k)) != v for k, v in requires):
            rej("require_failed")
            continue
        if args.score_column and args.min_score is not None:
            try:
                if float(row.get(args.score_column)) < args.min_score:
                    rej("low_score")
                    continue
            except (TypeError, ValueError):
                rej("score_missing")
                continue
        if args.max_score_column and args.max_score is not None:
            try:
                if float(row.get(args.max_score_column)) > args.max_score:
                    rej("high_score")
                    continue
            except (TypeError, ValueError):
                rej("score_missing")
                continue
        if args.match_column and args.match_values:
            value = str(row.get(args.match_column))
            if value not in args.match_values:
                rej(f"match:{value[:40]}")
                continue
        text = render_row(row, args)
        ok, reason = quality_text(text, args.min_chars, args.max_chars,
                                  args.min_words, args.min_alpha)
        if not ok:
            rej(reason)
            continue
        h = norm_hash(text)
        if h in seen:
            rej("duplicate")
            continue
        seen.add(h)
        accepted_hashes.append(h)
        category = classify(text, args.lang) if args.classify else "general"
        split = "eval" if holdout_mod and int(h[:8], 16) % holdout_mod == 0 else "train"
        w = writer_for(args.lang, category, split)
        w.add(text)
        w.maybe_flush()
        src = str(row.get("source") or "?")
        state["by_source"][src] = state["by_source"].get(src, 0) + 1
        state["accepted"] += 1
        if state["accepted"] % 5000 == 0:
            for writer in writers.values():
                writer.flush()
            tmp = state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(state_path)
            print(f"  {state['accepted']:,} kabul (bu kosu: "
                  f"{state['accepted']-start_accepted:,}/{args.max_docs})", flush=True)
        if state["accepted"] >= target:
            break
    for writer in writers.values():
        writer.flush()
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    # Gelecekteki cross-corpus dedup icin kabul edilen dokuman hash'leri.
    meta_path = args.out / "ingest_meta.json"
    previous_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    docs_meta = (previous_meta.get("docs_meta") or []) + \
        [{"hash": h} for h in accepted_hashes]
    meta_tmp = meta_path.with_suffix(".json.tmp")
    meta_tmp.write_text(json.dumps({"dataset": args.dataset, "config": args.config,
                                    "lang": args.lang, "stats": state,
                                    "docs_meta": docs_meta}, ensure_ascii=False), encoding="utf-8")
    meta_tmp.replace(meta_path)
    print(json.dumps({k: state[k] for k in ("seen", "accepted", "rejected", "by_source")},
                     ensure_ascii=False)[:1200])

    # Rust encode_docs: her .bin -> .btok + sayim
    for (category, split), _ in sorted(writers.items()):
        tdir = args.out / ("eval_text" if split == "eval" else "text") / args.lang / category
        bdir = args.out / ("eval" if split == "eval" else "tokenized") / args.lang / category
        bdir.mkdir(parents=True, exist_ok=True)
        for bin_path in sorted(tdir.glob("*.bin")):
            csvp = tdir / f"{bin_path.stem}.counts.csv"
            proc = subprocess.run([str(encoder), str(args.vocab), str(bin_path),
                                   str(bdir / f"{bin_path.stem}.btok"), str(csvp)],
                                  capture_output=True, text=True)
            if proc.returncode:
                print(proc.stderr[-800:])
                return proc.returncode
        toks = sum((p.stat().st_size - 20) // 2 for p in bdir.glob("*.btok"))
        print(f"{split}/{category}: {toks:,} token -> {bdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



