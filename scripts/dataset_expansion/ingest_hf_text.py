"""Genel HF metin ingest'i: streaming -> kalite -> dedup -> kategori -> BTID.

Mevcut TR/EN havuzuna karsi exact dedup (normalize hash), dil filtresi,
istege bagli anahtar-kelime kategori yonlendirmesi (history > culture > general),
resume (state.json), disk guard ve Rust tokenizer ile paketleme.

Kullanim:
  python scripts/dataset_expansion/ingest_hf_text.py --out <dir> \
    --dataset hasankursun/turkish-corpus-100b --config pretrain \
    --lang tr --max-docs 1000000 \
    --dedup-dirs D:\\projects\\bozkurt\\data\\filtered\\tr \
    --tokenizer-bin D:\\projects\\bozkurt\\native\\target\\release\\tokenizer.exe \
    --vocab D:\\projects\\bozkurt\\data\\tokenizer_16k_v2.vocab --classify
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dataset_expansion.ingest_finemath import BANNED  # noqa: E402
from dataset_expansion.pack import norm_hash, scan_existing_hashes  # noqa: E402


def quality_text(text: str, min_chars: int, max_chars: int, min_words: int, min_alpha: float = 0.45) -> tuple[bool, str]:
    """Parametreli kalite kapisi (SFT ornekleri dogal metinden kisadir)."""
    if len(text) < min_chars:
        return False, "too_short"
    if len(text) > max_chars:
        return False, "too_large"
    if len(text.split()) < min_words:
        return False, "too_few_words"
    alpha = sum(c.isalpha() for c in text) / max(1, len(text))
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

MIN_FREE_BYTES = 15 * 1024 ** 3


def classify(text: str, lang: str) -> str:
    from download_corpus import CULTURE_KEYWORDS, HISTORY_KEYWORDS, contains_keyword

    head = text[:4000]
    if contains_keyword(head, HISTORY_KEYWORDS.get(lang, [])):
        return "history"
    if contains_keyword(head, CULTURE_KEYWORDS.get(lang, [])):
        return "culture"
    return "general"


class ShardWriter:
    def __init__(self, directory: Path, shard_records: int):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.shard_records = shard_records
        idxs = [int(m.group(1)) for p in directory.glob("shard_*.txt")
                if (m := re.search(r"(\d+)", p.stem))]
        self.index = (max(idxs) + 1) if idxs else 0
        self.buf: list[str] = []

    def add(self, text: str) -> None:
        self.buf.append(text)
        if len(self.buf) >= self.shard_records:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        p = self.directory / f"shard_{self.index:05d}.txt"
        tmp = p.with_suffix(".txt.tmp")
        tmp.write_text("\n\n".join(self.buf) + "\n", encoding="utf-8")
        tmp.replace(p)
        self.index += 1
        self.buf = []


def main() -> int:
    ap = argparse.ArgumentParser(description="Genel HF metin ingest")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--text-column", default="text")
    ap.add_argument("--lang-field", default=None, help="or. language")
    ap.add_argument("--lang", required=True, choices=("tr", "en"))
    ap.add_argument("--max-docs", type=int, required=True)
    ap.add_argument("--dedup-dirs", nargs="*", type=Path, default=[])
    ap.add_argument("--tokenizer-bin", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--shard-records", type=int, default=2000)
    ap.add_argument("--classify", action="store_true")
    ap.add_argument("--seed-skip", type=int, default=0)
    ap.add_argument("--min-chars", type=int, default=500)
    ap.add_argument("--max-chars", type=int, default=60000)
    ap.add_argument("--min-words", type=int, default=60)
    ap.add_argument("--min-alpha", type=float, default=0.45, help="harf orani esigi (kod icin 0.30)")
    ap.add_argument("--instruction-column", default=None,
                    help="SFT: talimat sutunu (verilirse text sutunu yerine kullanilir)")
    ap.add_argument("--input-column", default=None)
    ap.add_argument("--output-column", default=None)
    ap.add_argument("--score-column", default=None,
                    help="sayisal kalite sutunu (or. average_test_score)")
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument("--max-score-column", default=None,
                    help="ust sinir uygulanacak sayisal sutun (or. nsfw_prob)")
    ap.add_argument("--max-score", type=float, default=None)
    ap.add_argument("--match-column", default=None,
                    help="deger listesine gore filtre sutunu (or. genre_label)")
    ap.add_argument("--match-values", nargs="*", default=None)
    ap.add_argument("--messages-column", default=None,
                    help="cok-turlu sohbet sutunu (role/content listesi; metinse literal_eval)")
    args = ap.parse_args()

    free = shutil.disk_usage(args.out.anchor or ".").free
    if free < MIN_FREE_BYTES:
        raise SystemExit(f"disk guard: {free/1e9:.1f}GB < 15GB")
    if not args.vocab.exists():
        raise SystemExit(f"vocab yok: {args.vocab}")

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

    from datasets import load_dataset

    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True) \
        if args.config else load_dataset(args.dataset, split=args.split, streaming=True)

    writers: dict[str, ShardWriter] = {}
    seen: set[str] = set(forbidden)
    start_accepted = state["accepted"]
    accepted_target = start_accepted + args.max_docs

    def rej(k: str) -> None:
        state["rejected"][k] = state["rejected"].get(k, 0) + 1

    skip = args.seed_skip
    for row in ds:
        if skip > 0:
            skip -= 1
            continue
        state["seen"] += 1
        if args.lang_field and row.get(args.lang_field) not in (None, args.lang):
            rej(f"lang:{row.get(args.lang_field)}")
            continue
        if args.score_column and args.min_score is not None:
            try:
                score = float(row.get(args.score_column))
            except (TypeError, ValueError):
                rej("score_missing")
                continue
            if score < args.min_score:
                rej("low_score")
                continue
        if args.max_score_column and args.max_score is not None:
            try:
                score = float(row.get(args.max_score_column))
            except (TypeError, ValueError):
                rej("score_missing")
                continue
            if score > args.max_score:
                rej("high_score")
                continue
        if args.match_column and args.match_values:
            value = str(row.get(args.match_column))
            if value not in args.match_values:
                rej(f"match:{value[:40]}")
                continue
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
            text = "\n\n".join(parts)
        elif args.instruction_column:
            instr = str(row.get(args.instruction_column) or "").strip()
            inp = str(row.get(args.input_column) or "").strip() if args.input_column else ""
            outp = str(row.get(args.output_column) or "").strip() if args.output_column else ""
            if inp in ("None", "nan"):
                inp = ""
            text = f"### Instruction:\n{instr}" + (f"\n\n{inp}" if inp else "") + \
                   f"\n\n### Response:\n{outp}"
        else:
            text = (row.get(args.text_column) or "").strip()
        ok, reason = quality_text(text, args.min_chars, args.max_chars, args.min_words, args.min_alpha)
        if not ok:
            rej(reason)
            continue
        h = norm_hash(text)
        if h in seen:
            rej("duplicate")
            continue
        seen.add(h)
        cat = classify(text, args.lang) if args.classify else "general"
        if cat not in writers:
            writers[cat] = ShardWriter(args.out / "text" / args.lang / cat, args.shard_records)
        writers[cat].add(text)
        src = str(row.get("source") or "?")
        state["by_source"][src] = state["by_source"].get(src, 0) + 1
        state["accepted"] += 1
        if state["accepted"] % 5000 == 0:
            for w in writers.values():
                w.flush()
            tmp = state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(state_path)
            print(f"  {state['accepted']:,} kabul (bu kosu: {state['accepted']-start_accepted:,}/{args.max_docs})", flush=True)
        if state["accepted"] >= accepted_target:
            break
    for w in writers.values():
        w.flush()
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: state[k] for k in ("seen", "accepted", "rejected", "by_source")},
                     ensure_ascii=False)[:1500])

    # Tokenize: her (dil,kategori) metin dizini ayri
    for cat_dir in sorted((args.out / "text" / args.lang).glob("*")):
        if not list(cat_dir.glob("*.txt")):
            continue
        outdir = args.out / "tokenized" / args.lang / cat_dir.name
        outdir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run([str(args.tokenizer_bin), "encode-doc-dir", str(args.vocab),
                               str(cat_dir), str(outdir)], capture_output=True, text=True)
        if proc.returncode:
            print(proc.stdout[-800:], proc.stderr[-800:])
            return proc.returncode
        toks = sum((p.stat().st_size - 20) // 2 for p in outdir.glob("*.btok"))
        print(f"{cat_dir.name}: {toks:,} token -> {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

