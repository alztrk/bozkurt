"""Staging koleksiyonlarini nihai tokenizer ile SAYAR (yazmaz).

- Uzunluk-onekli ikili kayitlar (.bin): `encode_docs --count-only`
- Duz metin dizinleri (.txt): `tokenizer count-doc-dir`

Kullanim:
  python scripts/dataset_expansion/final_token_audit.py --vocab <vocab> \
      --staging data/dataset_expansion --out archive/docs/...json [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
EXCLUDE = {"hf_cache", "dedup_cache", "v6_tokenizer", "quarantine"}


def native(name: str) -> Path:
    for candidate in (ROOT / "native" / "target" / "release" / (name + ".exe"),
                      ROOT / "native" / "target" / "release" / name):
        if candidate.exists():
            return candidate
    raise SystemExit(f"native binary yok: {name}")


def count_bin(encoder: Path, vocab: Path, path: Path) -> int:
    proc = subprocess.run([str(encoder), str(vocab), str(path), "-", "-", "--count-only"],
                          capture_output=True, text=True, encoding="utf-8")
    if proc.returncode:
        raise SystemExit(f"{path}: {proc.stderr[-400:]}")
    return int(re.search(r"(\d+) token", proc.stdout).group(1))


def count_txt_dir(tokenizer: Path, vocab: Path, directory: Path, workers: int) -> int:
    proc = subprocess.run([str(tokenizer), "count-doc-dir", str(vocab), str(directory),
                           str(workers)], capture_output=True, text=True, encoding="utf-8")
    if proc.returncode:
        raise SystemExit(f"{directory}: {proc.stderr[-400:]}")
    return int(proc.stdout.strip().splitlines()[-1])


def lang_of(path: Path, collection: Path) -> str:
    parts = path.relative_to(collection).parts
    for marker in ("text", "eval_text"):
        if marker in parts:
            i = parts.index(marker)
            if i + 1 < len(parts):
                return parts[i + 1]
    return "und"


def is_eval_path(path: Path, collection: Path) -> bool:
    """Yol bir eval/eval_text kolu mu?"""
    return bool(set(path.relative_to(collection).parts) & {"eval", "eval_text"})


def main() -> int:
    ap = argparse.ArgumentParser(description="Nihai tokenizer ile staging sayimi")
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--staging", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    encoder = native("encode_docs")
    tokenizer = native("tokenizer")
    report = {}
    by_lang = {"tr": 0, "en": 0, "und": 0}
    grand_train = grand_eval = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for collection in sorted(args.staging.iterdir()):
            if not collection.is_dir() or collection.name in EXCLUDE:
                continue
            bins = sorted(p for p in collection.rglob("*.bin")
                          if set(p.relative_to(collection).parts) & {"text", "eval_text"})
            txt_dirs = sorted({p.parent for p in collection.rglob("*.txt")
                               if set(p.relative_to(collection).parts) & {"text", "eval_text"}})
            if not bins and not txt_dirs:
                continue
            train = eval_ = 0
            if bins:
                counts = list(pool.map(
                    lambda p: (lang_of(p, collection), is_eval_path(p, collection),
                               count_bin(encoder, args.vocab, p)), bins))
                for lang, ev, c in counts:
                    by_lang[lang] = by_lang.get(lang, 0) + c
                    if ev:
                        eval_ += c
                    else:
                        train += c
            for d in txt_dirs:
                c = count_txt_dir(tokenizer, args.vocab, d, args.workers)
                lang = lang_of(d, collection)
                by_lang[lang] = by_lang.get(lang, 0) + c
                if is_eval_path(d, collection):
                    eval_ += c
                else:
                    train += c
            report[collection.name] = {"train": train, "eval": eval_}
            grand_train += train
            grand_eval += eval_
            print(f"{collection.name:32s} train {train:>14,} eval {eval_:>12,}", flush=True)
    report["_TOTAL"] = {"train": grand_train, "eval": grand_eval}
    report["_BY_LANG"] = by_lang
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(args.out)
    print(f"TOPLAM nihai token: train {grand_train:,} eval {grand_eval:,} | dil: {by_lang} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



