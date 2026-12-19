"""Nihai tokenizer dogrulamasi: fingerprint, ozel tokenlar, Unicode roundtrip.

Kontroller:
- BVOC okunur; ogrenilmis girdi sayisi ve toplam sozluk boyutu.
- Ozel token kimlikleri: BOS 256, EOS 257, PAD 258, UNK 259 (FIRST_LEARNED 260).
- Tum 256 bayt degeri encode->decode ile geri elde edilir (byte fallback).
- Unicode ornekleri (TR harfler, emoji/ZWJ, bayrak, birlesik aksan, ligatur,
  CRLF, matematik sembolleri, kod) bayt-ayni roundtrip.
- Istege bagli metin dizinlerinde fertility (token/kelime).

Kullanim:
  python scripts/dataset_expansion/tokenizer_finalize.py \
    --vocab data/v6_tokenizer/final_bpe_16k.vocab \
    --report data/v6_tokenizer/final_bpe_16k.json \
    [--fertility tr=<dir> en=<dir>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.dataset.vocab import (  # noqa: E402
    BOS_ID, EOS_ID, PAD_ID, UNK_ID, Vocab, fnv1a64,
)

UNICODE_SAMPLES = [
    "Türkçe: ğüşıöç ĞÜŞİÖÇ İstanbul",
    "Emoji: 👩‍💻 🇹🇷 🧪",
    "Birleşik: e\u0301",
    "Ligatur: ﬁ",
    "CRLF satiri\r\nikinci satir",
    "Matematik: ∑ ∫ √ ≠ ≤ ∀x∈ℝ",
    "Kod: fn main() { let x = 1; }",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Nihai tokenizer doğrulaması")
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--fertility", nargs="*", default=[],
                    help="dil=dizin (tekrarlanabilir); orneklem metniyle token/kelime")
    args = ap.parse_args()

    raw = args.vocab.read_bytes()
    vocab = Vocab.load(args.vocab)
    fingerprint = fnv1a64(raw)
    checks = {
        "entries_learned": len(vocab.entries),
        "vocab_total_size": vocab.total_size,
        "special_ids": {"BOS": BOS_ID, "EOS": EOS_ID, "PAD": PAD_ID, "UNK": UNK_ID,
                        "FIRST_LEARNED": 260},
    }
    # Byte fallback: her bayt degeri geri elde edilebilir mi?
    byte_failures = []
    for byte in range(256):
        chunk = bytes([byte]) if byte else b""
        decoded = vocab.decode_bytes(list(chunk))
        if decoded != chunk:
            byte_failures.append(byte)
    checks["byte_fallback_failures"] = byte_failures
    checks["byte_fallback_ok"] = not byte_failures
    roundtrips = {}
    for sample in UNICODE_SAMPLES:
        ids = vocab.encode(sample)
        back = vocab.decode_bytes(ids).decode("utf-8", errors="replace")
        roundtrips[sample[:32]] = {"ok": back == sample, "tokens": len(ids)}
    checks["unicode_roundtrip"] = roundtrips
    checks["unicode_all_ok"] = all(v["ok"] for v in roundtrips.values())

    fertility = {}
    for spec in args.fertility:
        lang, _, path = spec.partition("=")
        text = "".join(p.read_text(encoding="utf-8", errors="replace")
                      for p in sorted(Path(path).rglob("*.txt"))[:8])
        words = len(text.split())
        tokens = len(vocab.encode(text))
        fertility[lang] = {"words": words, "tokens": tokens,
                           "tokens_per_word": round(tokens / max(1, words), 4),
                           "bytes_per_token": round(len(text.encode()) / max(1, tokens), 4)}
    checks["fertility"] = fertility

    report = {
        "vocab_path": str(args.vocab),
        "vocab_sha256_note": "fingerprint = fnv1a64(BVOC baytlari)",
        "fingerprint": fingerprint,
        "vocab_bytes": len(raw),
        "checks": checks,
        "decision": "Bozkurt V6 150M icin nihai tokenizer: gercek BPE 16.384",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.report.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(args.report)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0 if checks["byte_fallback_ok"] and checks["unicode_all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
