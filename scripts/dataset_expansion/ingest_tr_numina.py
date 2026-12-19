"""ituperceptron/turkish-math-186k ingest (TR matematik).

Provenance: AI-MO/project-numina NuminaMath-1.5'in (Apache-2.0) Turkce
cevirisi (ituperceptron, Gemini-2.0-flash cevirisi). Repo kartinda ayrica
lisans etiketi yoktur; ust kaynagin Apache-2.0 kosullari + atif burada
kaydedilir (bkz. docs/dataset-expansion.md). Ceviri kalitesi riskine karsi:
- problem_is_valid=='Evet' ve solution_is_valid=='Evet' filtresi,
- benchmark isaretcisi eleme, kalite heuristic'leri, exact dedup
  (kendi icinde + mevcut TR math havuzu),
- ornekleme denetimi (bkz. --audit-sample; elden gecirilmis rapor docs'ta).

Cikti: <out>/text/tr/math + eval_text/tr/math -> Rust tokenizer -> BTID.
Disk guard: bos alan 15GB altindaysa baslamaz.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dataset_expansion.ingest_finemath import BANNED, quality_ok  # noqa: E402
from dataset_expansion.pack import norm_hash, scan_existing_hashes  # noqa: E402

MIN_FREE_BYTES = 15 * 1024 ** 3


def render(row) -> str:
    return (f"Soru: {row['problem'].strip()}\n\nÇözüm: {row['solution'].strip()}\n\n"
            f"Cevap: {row['answer']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="TR NuminaMath cevirisi ingest")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-docs", type=int, default=186000)
    ap.add_argument("--tokenizer-bin", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--dedup-math-dir", type=Path, default=None)
    ap.add_argument("--shard-records", type=int, default=2000)
    ap.add_argument("--audit-sample", type=int, default=0,
                    help="kabul edilen ilk N dokumani audit_sample.txt olarak da yaz")
    args = ap.parse_args()

    free = shutil.disk_usage(args.out.anchor or ".").free
    if free < MIN_FREE_BYTES:
        raise SystemExit(f"disk guard: bos alan {free/1e9:.1f}GB < 15GB, baslanmiyor")

    from datasets import load_dataset

    forbidden = scan_existing_hashes(args.dedup_math_dir) if args.dedup_math_dir else set()
    print(f"mevcut TR math hash'leri: {len(forbidden)}")

    ds = load_dataset("ituperceptron/turkish-math-186k", split="train", streaming=True)
    train_dir = args.out / "text" / "tr" / "math"
    eval_dir = args.out / "eval_text" / "tr" / "math"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    stats = {"seen": 0, "accepted_train": 0, "accepted_eval": 0, "rejected": {}}
    by_source: dict[str, int] = {}
    seen: set[str] = set()
    tbuf, ebuf, audit_buf = [], [], []
    tidx = eidx = 0

    def flush(buf, d, idx):
        if not buf:
            return idx
        p = d / f"shard_{idx:05d}.txt"
        tmp = p.with_suffix(".txt.tmp")
        tmp.write_text("\n\n".join(buf) + "\n", encoding="utf-8")
        tmp.replace(p)
        return idx + 1

    def rej(key):
        stats["rejected"][key] = stats["rejected"].get(key, 0) + 1

    accepted = 0
    for row in ds:
        stats["seen"] += 1
        if (row.get("problem_is_valid") or "") != "Evet":
            rej("problem_invalid"); continue
        if (row.get("solution_is_valid") or "") != "Evet":
            rej("solution_invalid_or_incomplete"); continue
        text = render(row)
        ok, reason = quality_ok(text)
        if not ok:
            # quality_ok benchmark marker'i da kapsar (BANNED)
            rej(reason); continue
        h = norm_hash(text)
        if h in seen or h in forbidden:
            rej("duplicate"); continue
        seen.add(h)
        src = row.get("source") or "?"
        by_source[src] = by_source.get(src, 0) + 1
        is_eval = int(h[:4], 16) % 20 == 0
        if len(audit_buf) < args.audit_sample:
            audit_buf.append(text)
        (ebuf if is_eval else tbuf).append(text)
        stats["accepted_eval" if is_eval else "accepted_train"] += 1
        accepted += 1
        if len(tbuf) >= args.shard_records:
            tidx = flush(tbuf, train_dir, tidx); tbuf = []
        if len(ebuf) >= args.shard_records:
            eidx = flush(ebuf, eval_dir, eidx); ebuf = []
        if accepted >= args.max_docs:
            break
    tidx = flush(tbuf, train_dir, tidx)
    eidx = flush(ebuf, eval_dir, eidx)

    if audit_buf:
        (args.out / "audit_sample.txt").write_text("\n\n=====DOC=====\n\n".join(audit_buf), encoding="utf-8")
    (args.out / "ingest_meta.json").write_text(json.dumps(
        {"stats": stats, "by_source": by_source, "license_note":
         "Upstream project-numina/NuminaMath-1.5 Apache-2.0; TR translation by ituperceptron (Gemini-2.0-flash)."},
        ensure_ascii=False, indent=1), encoding="utf-8")

    for split, tdir in (("train", train_dir), ("eval", eval_dir)):
        if not list(tdir.glob("*.txt")):
            continue
        outdir = args.out / ("eval" if split == "eval" else "tokenized") / "tr" / "math"
        outdir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run([str(args.tokenizer_bin), "encode-doc-dir", str(args.vocab), str(tdir), str(outdir)],
                              capture_output=True, text=True)
        if proc.returncode:
            print(proc.stdout[-1000:], proc.stderr[-1000:])
            return proc.returncode
        toks = sum((p.stat().st_size - 20) // 2 for p in outdir.glob("*.btok"))
        print(f"{split}: {toks:,} token (TR math)")
    print(json.dumps(stats, ensure_ascii=False))
    print(json.dumps(by_source, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
