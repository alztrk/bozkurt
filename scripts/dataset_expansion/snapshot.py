"""Sürümlenmiş corpus snapshot manifesti: tek doğruluk kaynağı.

Ana corpus (data/tokenized_v6) BTID başlıklarından birebir okunur: nihai
tokenizer fingerprint'i, dil/kategori bazında token, shard sayısı. Staging
koleksiyonları ise `final_token_audit.py` çıktısından (train/eval ayrık,
nihai tokenizer ile) alınır. Fiziksel kopya oluşturmaz.

Kullanim:
  python scripts/dataset_expansion/snapshot.py build \
      --staging-final-tokens data/v6_tokenizer/staging_final_tokens.json \
      --out data/SNAPSHOT_v6.json
  python scripts/dataset_expansion/snapshot.py verify --snapshot data/SNAPSHOT_v6.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
VOCAB = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"
FINGERPRINT = 7704091608306739673
VOCAB_SIZE = 16000
MAIN = ROOT / "data" / "tokenized_v6"
HEADER = struct.Struct("<4sHHIQ")
SCHEMA = "bozkurt.snapshot/2"


def scan_main() -> dict:
    by_lang: dict[str, int] = {}
    by_category: dict[str, int] = {}
    shards = 0
    bad = 0
    for path in sorted(MAIN.rglob("*.btok")):
        with open(path, "rb") as fh:
            magic, version, _r, vocab_size, fingerprint = HEADER.unpack(fh.read(20))
        if magic != b"BTID" or version != 2 or vocab_size != VOCAB_SIZE or fingerprint != FINGERPRINT:
            bad += 1
        tokens = (path.stat().st_size - 20) // 2
        rel = path.relative_to(MAIN)
        lang = rel.parts[0] if len(rel.parts) >= 3 else "und"
        cat = rel.parts[1] if len(rel.parts) >= 3 else "general"
        by_lang[lang] = by_lang.get(lang, 0) + tokens
        by_category[cat] = by_category.get(cat, 0) + tokens
        shards += 1
    return {
        "path": str(MAIN.relative_to(ROOT)),
        "shards": shards,
        "tokens": sum(by_lang.values()),
        "by_lang": dict(sorted(by_lang.items())),
        "by_category": dict(sorted(by_category.items())),
        "fingerprint_mismatches": bad,
    }


def scan_staging(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    collections = {k: v for k, v in data.items() if not k.startswith("_") and isinstance(v, dict)}
    train = sum(v.get("train", 0) for v in collections.values())
    eval_ = sum(v.get("eval", 0) for v in collections.values())
    return {
        "source": str(path),
        "collections": collections,
        "train_tokens": train,
        "eval_tokens": eval_,
        "by_lang_all": {k: v for k, v in (data.get("_BY_LANG") or {}).items()},
    }


def digest(manifest: dict) -> str:
    payload = json.dumps({k: v for k, v in manifest.items() if k != "sha256"},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build(staging_path: Path) -> dict:
    main = scan_main()
    staging = scan_staging(staging_path)
    manifest = {
        "schema": SCHEMA,
        "tokenizer": {"name": "Bozkurt V6 gerçek BPE 16.384",
                      "vocab_path": str(VOCAB.relative_to(ROOT)),
                      "vocab_size": VOCAB_SIZE, "fingerprint": FINGERPRINT},
        "main_corpus": main,
        "staging": staging,
        "pool": {
            "train_tokens": main["tokens"] + staging["train_tokens"],
            "eval_tokens": staging["eval_tokens"],
        },
        "roi": {
            "main_corpus": "data/tokenized_v6 yalnızca ana corpus'tur",
            "staging": "data/dataset_expansion/* ayrı koleksiyonlar",
            "why_40b_vs_16_7b": "40,157B = ana corpus 16,697B + staging train; "
                                 "data/tokenized_v6 tek başına yalnızca 16,697B gösterir",
        },
        "notes": [
            "Eval/holdout eğitim toplamına sayılmaz.",
            "Holdout, subset.exe ile aynı hash bandı kuralından üretilir: train (frac>=0,05) ile kesişimi inşa gereği boştur.",
            "Yeni holdout: data/subsets_v6/holdout (835,9M token, nihai tokenizer).",
        ],
    }
    manifest["sha256"] = digest(manifest)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Corpus snapshot manifesti")
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--staging-final-tokens", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--snapshot", type=Path, required=True)
    args = ap.parse_args()

    if args.command == "build":
        manifest = build(args.staging_final_tokens)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(args.out)
        print(f"snapshot yazıldı: {args.out}")
        print(f"ana corpus {manifest['main_corpus']['tokens']:,} | "
              f"staging train {manifest['staging']['train_tokens']:,} eval {manifest['staging']['eval_tokens']:,}")
        print(f"HAVUZ(train) {manifest['pool']['train_tokens']:,} = "
              f"{manifest['pool']['train_tokens']/1e9:.3f}B")
        return 0 if manifest["main_corpus"]["fingerprint_mismatches"] == 0 else 1

    expected = json.loads(args.snapshot.read_text(encoding="utf-8"))
    actual = build(Path(expected["staging"]["source"]))
    problems = []
    for key in ("main_corpus", "staging", "pool"):
        if expected.get(key) != actual.get(key):
            problems.append(key)
    if expected.get("sha256") != digest(expected):
        problems.append("sha256 öz-tutarsızlığı")
    if problems:
        print("DOĞRULAMA BAŞARISIZ:", ", ".join(problems))
        return 1
    print(f"DOĞRULAMA TAMAM: havuz {actual['pool']['train_tokens']:,} train, "
          f"{actual['pool']['eval_tokens']:,} eval, tüm ana-corpus başlıkları nihai fingerprint ile uyumlu")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
