"""BTID shard'larini zlib ile sikistirip transfer paketi hazirlar.

Amac: tokenize edilmis veriyi yerelden HF Hub'a (ve oradan Colab'a) ucuz tasimak.
Her .btok, yanina .btok.zz olarak yazilir; goreli yol yapisi korunur.
Zlib seviye 6 olcumu: token akisinda ~3.7x (bkz. research/corpus-20b.md).

Kullanim:
    python scripts/pack_dataset.py data/subsets/150m --upload <hf-kullanici/bozkurt-150m> --private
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


def main() -> int:
    parser = argparse.ArgumentParser(description="BTID paketleyici (zlib).")
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--level", type=int, default=6, choices=range(0, 10))
    parser.add_argument("--upload", type=str, help="HF dataset repo id (or. kullanici/bozkurt-150m)")
    parser.add_argument("--public", action="store_true", help="repo gizli degil (varsayilan gizli)")
    args = parser.parse_args()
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


if __name__ == "__main__":
    raise SystemExit(main())
