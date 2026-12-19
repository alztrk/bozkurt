"""Ayni HF kaynagini ayrik satir araliklarinda paralel isler.

Her worker `ingest.py`'yi ayri bir surec olarak, kendi `--seed-skip`,
`--max-rows` ve `--out` degeriyle calistirir. Araliklar ayrik oldugundan
worker'lar arasi kopya olusmaz; her worker kendi diliminde mevcut havuza
karsi dedup yapar.

Kullanim:
  python scripts/dataset_expansion/ingest_parallel.py \
      --workers 4 --rows-per-worker 1500000 --start-skip 5328034 \
      --base-out <dir> -- \
      --dataset hasankursun/turkish-corpus-100b --config pretrain \
      --lang tr --lang-field language --max-docs 999999 \
      --dedup-dirs ... --classify \
      --tokenizer-bin <native>/tokenizer.exe --vocab data/tokenizer_16k_v2.vocab
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
INGEST = ROOT / "scripts" / "dataset_expansion" / "ingest.py"


def main() -> int:
    argv = sys.argv[1:]
    if "--" in argv:
        own, extra = argv[: argv.index("--")], argv[argv.index("--") + 1:]
    else:
        own, extra = argv, []
    ap = argparse.ArgumentParser(description="Paralel dilim ingest")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rows-per-worker", type=int, required=True)
    ap.add_argument("--start-skip", type=int, default=0)
    ap.add_argument("--base-out", type=Path, required=True)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args(own)
    if not extra:
        ap.error("ingest argumanlari '--' sonrasina yazilmali")

    args.base_out.mkdir(parents=True, exist_ok=True)
    procs = []
    started = time.time()
    for i in range(args.workers):
        out = args.base_out / f"w{i:02d}"
        cmd = [args.python, str(INGEST), "--out", str(out),
               "--seed-skip", str(args.start_skip + i * args.rows_per_worker),
               "--max-rows", str(args.rows_per_worker),
               "--max-docs", str(args.rows_per_worker)] + extra
        log = open(args.base_out / f"w{i:02d}.log", "w", encoding="utf-8")
        procs.append((i, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
        print(f"worker {i}: skip={args.start_skip + i * args.rows_per_worker:,} "
              f"rows={args.rows_per_worker:,} -> {out}", flush=True)

    failed = []
    for i, proc, log in procs:
        code = proc.wait()
        log.close()
        if code != 0:
            failed.append(i)
        print(f"worker {i}: exit {code}", flush=True)
    elapsed = time.time() - started
    total = 0
    for i in range(args.workers):
        d = args.base_out / f"w{i:02d}"
        if d.exists():
            total += sum((p.stat().st_size - 20) // 2 for p in d.rglob("*.btok"))
    print(f"toplam {total:,} token, {elapsed:.0f} s, "
          f"{total / max(elapsed, 1e-9) / 1e3:,.0f}K tok/s, hatali worker: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
