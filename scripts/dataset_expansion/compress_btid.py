"""BTID shard'larini zstd ile sikistirir ve kayipsiz roundtrip dogrular.

Bicim (.btok.zst): 20 baytlik BTID basligi duz, ardindan zstd cerceveleri
(token govdesi, 8MB parcalar). Okuyucu basligi okur, govdeyi cozer.
Egitim yolu hala duz BTID okur; bu arac depolama/arşiv icin olcup onerir.

Kullanim:
  python scripts/dataset_expansion/compress_btid.py --input <tokenized dizin> \
      --out <dir> [--level 12] [--keep] [--verify-all]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import zstandard as zstd

HEADER = 20
CHUNK = 8 * 1024 * 1024


def compress_file(src: Path, dst: Path, level: int) -> tuple[int, int, float]:
    data = src.read_bytes()
    header, body = data[:HEADER], data[HEADER:]
    t0 = time.time()
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(header)
        c = zstd.ZstdCompressor(level=level)
        fh.write(c.compress(body))
    tmp.replace(dst)
    elapsed = time.time() - t0
    return len(data), dst.stat().st_size, elapsed


def decompress_file(src: Path, dst: Path) -> None:
    data = src.read_bytes()
    header, body = data[:HEADER], data[HEADER:]
    dctx = zstd.ZstdDecompressor()
    out = dctx.decompress(body)  # boyut siniri icin max_output_size verilebilir
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(header + out)
    tmp.replace(dst)


def main() -> int:
    ap = argparse.ArgumentParser(description="BTID -> zstd sikistirma + roundtrip dogrulama")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--level", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="ilk N shard (0 = hepsi)")
    ap.add_argument("--verify-all", action="store_true")
    args = ap.parse_args()

    files = sorted(args.input.rglob("*.btok"))
    if args.limit:
        files = files[: args.limit]
    total_in = total_out = 0
    total_time = 0.0
    verified = 0
    t_start = time.time()
    for i, src in enumerate(files):
        rel = src.relative_to(args.input)
        dst = args.out / rel.with_suffix(rel.suffix + ".zst")
        dst.parent.mkdir(parents=True, exist_ok=True)
        n_in, n_out, dt = compress_file(src, dst, args.level)
        total_in += n_in
        total_out += n_out
        total_time += dt
        if args.verify_all or i % max(1, len(files) // 20) == 0:
            tmp = dst.with_suffix(".verify.btok")
            decompress_file(dst, tmp)
            if tmp.read_bytes() != src.read_bytes():
                raise SystemExit(f"ROUNDTRIP FARK: {src}")
            tmp.unlink()
            verified += 1
    wall = time.time() - t_start
    report = {
        "files": len(files),
        "input_bytes": total_in,
        "output_bytes": total_out,
        "ratio": round(total_in / max(1, total_out), 3),
        "compress_seconds": round(total_time, 2),
        "wall_seconds": round(wall, 2),
        "MB_per_s": round(total_in / 1e6 / max(wall, 1e-9), 1),
        "verified_files": verified,
        "level": args.level,
    }
    print(json.dumps(report, indent=1))
    (args.out / "compression_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

