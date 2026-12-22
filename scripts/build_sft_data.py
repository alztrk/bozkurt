"""SFT verisi hazirlar: Dolly-15k -> V7 sozlugune tokenize -> btok shard'lari.

Format egitim kodunun completion-only ayracina uyar:
    ### Instruction:
    <talimat> [baglam]
    ### Response:
    <cevap>

Kullanim:
    python scripts/build_sft_data.py --out data/sft_v7/en
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.dataset import Vocab, fingerprint_of_vocab  # noqa: E402
from bozkurt.dataset.subset import _ShardWriter  # noqa: E402

INSTRUCTION = "### Instruction:\n"
RESPONSE = "\n\n### Response:\n"


def load_dolly() -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("databricks/databricks-dolly-15k",
                          "databricks-dolly-15k.jsonl", repo_type="dataset")
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def format_row(row: dict) -> str:
    instruction = row["instruction"].strip()
    if row.get("context"):
        instruction += "\n" + row["context"].strip()
    return INSTRUCTION + instruction + RESPONSE + row["response"].strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Dolly -> V7 SFT shard'lari.")
    parser.add_argument("--vocab", type=Path,
                        default=ROOT / "data/v6_tokenizer/final_bpe_16k.vocab")
    parser.add_argument("--out", type=Path, default=ROOT / "data/sft_v7/en")
    parser.add_argument("--max-tokens-per-shard", type=int, default=4_000_000)
    args = parser.parse_args()

    vocab = Vocab.load(args.vocab)
    fingerprint = fingerprint_of_vocab(args.vocab)
    writer = _ShardWriter(args.out, vocab.total_size, fingerprint,
                          args.max_tokens_per_shard)
    rows = load_dolly()
    tokens_total = 0
    from bozkurt.dataset.vocab import BOS_ID, EOS_ID
    for row in rows:
        ids = vocab.encode(format_row(row))
        if len(ids) < 8:
            continue
        # Dokuman sinirlari: completion-only maskesi BOS..EOS araliklarini kullanir.
        ids = [BOS_ID, *ids, EOS_ID]
        writer.add_document(np.asarray(ids, dtype=np.uint16))
        tokens_total += len(ids)
    writer.flush()
    print(json.dumps({"kayit": len(rows), "token": tokens_total,
                      "shard": writer.index, "out": str(args.out)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
