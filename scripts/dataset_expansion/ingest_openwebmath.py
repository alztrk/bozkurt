"""OpenWebMath (open-web-math/open-web-math, lisans: ODC-By) streaming ingest. Attribution: OpenWebMath (Paster et al.).

Kullanim:
  python scripts/dataset_expansion/ingest_openwebmath.py --out <dir> \
      --max-docs 20000 --tokenizer-bin <native>/tokenizer[.exe] \
      [--dedup-math-dir data/filtered/en/math]

Adimlar: streaming satirlar -> kalite + benchmark-kontaminasyon + exact-dedup
(ayrica mevcut EN math havuzuna karsi) -> metin shard'lari -> Rust tokenizer
(encode-doc-dir) -> BTID. Dokuman bazli holdout: normalize hash % 20 -> eval.
Kendi token sayisi alani yok; sayim BTID boyutundandir.
asıl sayim BTID boyutundandir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dataset_expansion.pack import norm_hash, scan_existing_hashes  # noqa: E402

BANNED = ["gsm8k", "hendrycks", "math-500", "math500", "minerva_math",
          "svamp", "mathqa", "putnam bench", "aime 202", "amc 202"]


def quality_ok(text: str) -> tuple[bool, str]:
    if len(text) < 500:
        return False, "too_short"
    if len(text) > 60000:
        return False, "too_large"
    words = text.split()
    if len(words) < 60:
        return False, "too_few_words"
    alpha = sum(c.isalpha() for c in text) / max(1, len(text))
    digits = sum(c.isdigit() for c in text) / max(1, len(text))
    if alpha < 0.45:
        return False, "low_alpha"
    if digits > 0.30:
        return False, "digit_heavy"
    lines = [l for l in text.splitlines() if l.strip()]
    if lines and len(set(lines)) / len(lines) < 0.7:
        return False, "repeated_lines"
    low = text.lower()
    if any(b in low for b in BANNED):
        return False, "benchmark_marker"
    if "\x00" in text or "�" in text:
        return False, "encoding"
    return True, "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenWebMath streaming ingest (ODC-By)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-docs", type=int, default=20000, help="kabul hedefi (dokuman)")
    
    ap.add_argument("--tokenizer-bin", type=Path, required=True)
    ap.add_argument("--dedup-meta", type=Path, nargs="*", default=[],
                    help="ingest_meta.json dosyalari: daha once islenmis dokumanlara karsi dedup")
    ap.add_argument("--dedup-math-dir", type=Path, default=None,
                    help="mevcut filtreli math dizinine karsi exact dedup")
    ap.add_argument("--shard-records", type=int, default=2000)
    ap.add_argument("--seed-skip", type=int, default=0, help="atlanan ham satir sayisi")
    ap.add_argument("--vocab", type=Path, default=None)
    args = ap.parse_args()

    import shutil as _sh
    _free = _sh.disk_usage(args.out.anchor or ".").free
    if _free < 15 * 1024 ** 3:
        raise SystemExit(f"disk guard: bos alan {_free/1e9:.1f}GB < 15GB, baslanmiyor")

    from datasets import load_dataset

    forbidden = scan_existing_hashes(args.dedup_math_dir) if args.dedup_math_dir else set()
    for meta_path in args.dedup_meta:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        extra = {d["hash"] for d in meta.get("docs_meta") or [] if d.get("hash")}
        forbidden |= extra
        print(f"dedup meta {meta_path.name}: {len(extra):,} hash")
    print(f"mevcut math havuzu hash'leri: {len(forbidden)}")

    ds = load_dataset("open-web-math/open-web-math", split="train", streaming=True)
    train_dir = args.out / "text" / "en" / "math"
    eval_dir = args.out / "eval_text" / "en" / "math"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    stats = {"seen": 0, "accepted_train": 0, "accepted_eval": 0, "rejected": {}}
    seen_hashes: set[str] = set()
    train_buf: list[str] = []
    eval_buf: list[str] = []
    train_idx = eval_idx = 0
    meta_rows: list[dict] = []

    def flush(buf, d, idx, split):
        if not buf:
            return idx
        name = f"shard_{idx:05d}.txt"
        p = d / name
        tmp = p.with_suffix(".txt.tmp")
        tmp.write_text("\n\n".join(buf) + "\n", encoding="utf-8")
        tmp.replace(p)
        return idx + 1

    accepted = 0
    for i, row in enumerate(ds):
        if i < args.seed_skip:
            continue
        stats["seen"] += 1
        text = (row.get("text") or "").strip()
        ok, reason = quality_ok(text)
        if not ok:
            stats["rejected"][reason] = stats["rejected"].get(reason, 0) + 1
            continue
        h = norm_hash(text)
        if h in seen_hashes or h in forbidden:
            stats["rejected"]["duplicate"] = stats["rejected"].get("duplicate", 0) + 1
            continue
        seen_hashes.add(h)
        is_eval = int(h[:4], 16) % 20 == 0
        meta_rows.append({"hash": h, "split": "eval" if is_eval else "train",
                          "chars": len(text), "url": (row.get("url") or "")[:200],
                          "their_tokens": None})
        (eval_buf if is_eval else train_buf).append(text)
        if is_eval:
            stats["accepted_eval"] += 1
        else:
            stats["accepted_train"] += 1
        accepted += 1
        if len(train_buf) >= args.shard_records:
            train_idx = flush(train_buf, train_dir, train_idx, "train"); train_buf = []
        if len(eval_buf) >= args.shard_records:
            eval_idx = flush(eval_buf, eval_dir, eval_idx, "eval"); eval_buf = []
        if accepted >= args.max_docs:
            break
    train_idx = flush(train_buf, train_dir, train_idx, "train")
    eval_idx = flush(eval_buf, eval_dir, eval_idx, "eval")

    (args.out / "ingest_meta.json").write_text(json.dumps(
        {"stats": stats, "docs_meta": meta_rows[:200000]}, ensure_ascii=False, indent=1), encoding="utf-8")

    # Tokenize (Rust binary, encode-doc-dir)
    vocab = args.vocab or (ROOT / "data" / "tokenizer_16k_v2.vocab")
    if not vocab.exists():
        raise SystemExit(f"vocab bulunamadi: {vocab} (--vocab gecin)")
    for split, tdir in (("train", train_dir), ("eval", eval_dir)):
        shards = sorted(tdir.glob("*.txt"))
        if not shards:
            continue
        outdir = args.out / ("eval" if split == "eval" else "tokenized") / "en" / "math"
        outdir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run([str(args.tokenizer_bin), "encode-doc-dir", str(vocab), str(tdir), str(outdir)],
                              capture_output=True, text=True)
        if proc.returncode:
            print(proc.stdout[-1000:], proc.stderr[-1000:])
            return proc.returncode
        toks = sum((p.stat().st_size - 20) // 2 for p in outdir.glob("*.btok"))
        print(f"{split}: {len(shards)} metin shard -> {toks:,} token (bizim tokenizer)")

    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

