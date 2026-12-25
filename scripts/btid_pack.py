"""BTID shard paketleme/acma (birlesik giris noktasi).

pack   : .btok -> .btok.zz (zlib; token akisinda ~3.7x) + opsiyonel HF Hub upload
unpack : .btok.zz -> .btok (BTID v2 baslik dogrulamali) + ornek shard ile saglama

Amac: tokenize edilmis veriyi yerelden HF Hub'a (ve oradan Colab'a) ucuz tasimak.
Goreli yol yapisi korunur; ayni .btok adina .btok.zz yanina yazilir.

Kullanim:
    python scripts/btid_pack.py pack data/subsets/150m \
        [--output DIZIN] [--level 6] [--upload kullanici/bozkurt-150m] [--public]
    python scripts/btid_pack.py unpack data/subsets/150m.packed --output data/subsets/150m
"""

import argparse
import zlib
from pathlib import Path


def pack_directory(source: Path, output: Path, level: int = 6) -> dict:
    files = sorted(source.rglob("*.btok"))
    if not files:
        raise ValueError(f"paketlenecek .btok yok: {source}")
    total_raw = 0
    total_packed = 0
    for path in files:
        relative = path.relative_to(source)
        data = path.read_bytes()
        packed = zlib.compress(data, level)
        target = output / relative.with_suffix(".btok.zz")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(packed)
        total_raw += len(data)
        total_packed += len(packed)
    return {
        "files": len(files),
        "raw_bytes": total_raw,
        "packed_bytes": total_packed,
        "ratio": total_raw / max(1, total_packed),
    }


def upload_to_hub(folder: Path, repo_id: str, private: bool) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as error:
        raise SystemExit(
            "huggingface_hub eksik: pip install -r requirements-corpus.txt"
        ) from error
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="dataset")
    print(f"yuklendi: https://huggingface.co/datasets/{repo_id}")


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


def _cmd_pack(args: argparse.Namespace) -> int:
    output = args.output or args.source.with_name(args.source.name + ".packed")
    stats = pack_directory(args.source, output, level=args.level)
    print(
        f"paketlendi: {stats['files']} dosya, "
        f"{stats['raw_bytes'] / 1e9:.2f} GB -> {stats['packed_bytes'] / 1e9:.2f} GB "
        f"({stats['ratio']:.2f}x) -> {output}"
    )
    if args.upload:
        upload_to_hub(output, args.upload, private=not args.public)
    return 0


def _cmd_unpack(args: argparse.Namespace) -> int:
    from bozkurt.dataset import load_shard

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_pack = sub.add_parser("pack", help="BTID shard'lari paketleyip (zlib) HF'e yukleyebilir")
    p_pack.add_argument("source", type=Path)
    p_pack.add_argument("--output", type=Path)
    p_pack.add_argument("--level", type=int, default=6, choices=range(0, 10))
    p_pack.add_argument("--upload", type=str, help="HF dataset repo id (or. kullanici/bozkurt-150m)")
    p_pack.add_argument("--public", action="store_true", help="repo gizli degil (varsayilan gizli)")
    p_pack.set_defaults(func=_cmd_pack)

    p_unpack = sub.add_parser("unpack", help="paketlenmis .btok.zz dosyalarini acar")
    p_unpack.add_argument("source", type=Path)
    p_unpack.add_argument("--output", type=Path, required=True)
    p_unpack.set_defaults(func=_cmd_unpack)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())