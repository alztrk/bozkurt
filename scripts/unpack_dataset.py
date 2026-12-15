"""Sikistirilmis .btok.zz paketlerini acip BTID shard'larina geri dondurur.

Colab akisi: HF Hub'dan inen paketi VM diskinde ac, sonra train --data ile
dogrudan bu dizini kullan (mmap).
"""

import argparse
import zlib
from pathlib import Path

from bozkurt.dataset import load_shard


def unpack_directory(source: Path, output: Path) -> dict:
    files = sorted(source.rglob("*.btok.zz"))
    if not files:
        raise ValueError(f"acacak .btok.zz yok: {source}")
    total_packed = 0
    total_raw = 0
    for path in files:
        relative = path.relative_to(source)
        data = zlib.decompress(path.read_bytes())
        # BTID basligini dogrula (magic/surum) - bozuk paketi erken yakala.
        if len(data) < 20 or data[:4] != b"BTID" or data[4:6] != (2).to_bytes(2, "little"):
            raise ValueError(f"acilan veri BTID v2 degil: {path}")
        target = output / relative.with_suffix("")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        total_packed += path.stat().st_size
        total_raw += len(data)
    return {"files": len(files), "packed_bytes": total_packed, "raw_bytes": total_raw}


def main() -> int:
    parser = argparse.ArgumentParser(description="BTID paket acici (zlib).")
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stats = unpack_directory(args.source, args.output)
    # Ilk shard'i okuyarak saglama yap.
    sample = next(args.output.rglob("*.btok"))
    shard = load_shard(sample)
    print(
        f"acildi: {stats['files']} dosya -> {stats['raw_bytes'] / 1e9:.2f} GB; "
        f"ornek shard token: {len(shard)}"
    )
    shard.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
