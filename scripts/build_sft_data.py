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


def load_hf_csv(dataset: str, filename: str | None,
                instruction_col: str = "instruction",
                input_col: str = "input",
                output_col: str = "output") -> list[dict]:
    """HF'teki CSV tabanli instruction setini Dolly semasina cevirir."""
    import csv

    from huggingface_hub import hf_hub_download

    if filename is None:
        from huggingface_hub import list_repo_files
        candidates = [f for f in list_repo_files(dataset, repo_type="dataset")
                      if f.endswith(".csv")]
        if len(candidates) != 1:
            raise SystemExit(f"CSV dosyasi belirsiz ({candidates}); --hf-file ver")
        filename = candidates[0]
    path = hf_hub_download(dataset, filename, repo_type="dataset")
    rows = []
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        cols = {name.strip(): name for name in (reader.fieldnames or [])}
        for col in (instruction_col, output_col):
            if col not in cols:
                raise SystemExit(f"kolon yok: {col!r}; mevcut: {list(cols)}")
        for item in reader:
            rows.append({
                "instruction": (item.get(cols[instruction_col]) or "").strip(),
                "context": (item.get(cols.get(input_col, "")) or "").strip()
                if input_col in cols else "",
                "response": (item.get(cols[output_col]) or "").strip(),
            })
    return rows


def format_row(row: dict) -> str:
    instruction = row["instruction"].strip()
    if row.get("context"):
        instruction += "\n" + row["context"].strip()
    return INSTRUCTION + instruction + RESPONSE + row["response"].strip()


def load_hf_json_conversations(path: str | Path,
                               max_rows: int | None = None):
    """OpenHermes tarzi JSON dizisi (conversations: human/gpt) - streaming.

    Her human->gpt cifti ayri bir egitim ornegi olur; onceki turlar baglama
    eklenir. 1,9 GB'lik dosya bellekte tutulmaz (ijson).
    """
    import ijson

    with open(path, "rb") as handle:
        for count, item in enumerate(ijson.items(handle, "item")):
            if max_rows is not None and count >= max_rows:
                break
            turns = item.get("conversations") or []
            history: list[str] = []
            for i in range(0, len(turns) - 1, 2):
                human, gpt = turns[i], turns[i + 1]
                if human.get("from") != "human" or gpt.get("from") != "gpt":
                    continue
                instruction = "\n".join([*history, human["value"].strip()])
                yield {"instruction": instruction, "context": "",
                       "response": gpt["value"].strip()}
                history.append(f"Kullanici: {human['value'].strip()}")
                history.append(f"Asistan: {gpt['value'].strip()}")


def load_parquet(path: str | Path, instruction_col: str, output_col: str,
                 input_col: str | None = None, max_rows: int | None = None):
    """Parquet instruction setini Dolly semasina cevirir (satir satir)."""
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    available = set(schema.names)
    if input_col not in available:
        input_col = None
    wanted = [c for c in (instruction_col, output_col, input_col)
              if c and c in available]
    table = pq.read_table(path, columns=wanted)
    if max_rows:
        table = table.slice(0, max_rows)
    for item in table.to_pylist():
        yield {
            "instruction": (item.get(instruction_col) or "").strip(),
            "context": (item.get(input_col) or "").strip() if input_col else "",
            "response": (item.get(output_col) or "").strip(),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Dolly/HF CSV -> V7 SFT shard'lari.")
    parser.add_argument("--vocab", type=Path,
                        default=ROOT / "data/v6_tokenizer/final_bpe_16k.vocab")
    parser.add_argument("--out", type=Path, default=ROOT / "data/sft_v7/en")
    parser.add_argument("--max-tokens-per-shard", type=int, default=4_000_000)
    parser.add_argument("--hf-dataset", default=None,
                        help="Dolly yerine HF CSV seti (ornek: merve/turkish_instructions)")
    parser.add_argument("--hf-file", default=None, help="CSV dosya adi (otomatik bulunur)")
    parser.add_argument("--parquet", type=Path, default=None,
                        help="Parquet instruction seti (instruction/output kolonlari)")
    parser.add_argument("--json-conversations", type=Path, default=None,
                        help="OpenHermes tarzi JSON (conversations: human/gpt), streaming")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="En fazla bu kadar ornek al (buyuk setlerde karisim ayari)")
    parser.add_argument("--instruction-col", default="instruction")
    parser.add_argument("--input-col", default="input")
    parser.add_argument("--output-col", default="output")
    args = parser.parse_args()

    vocab = Vocab.load(args.vocab)
    fingerprint = fingerprint_of_vocab(args.vocab)
    writer = _ShardWriter(args.out, vocab.total_size, fingerprint,
                          args.max_tokens_per_shard)
    if args.json_conversations:
        rows = load_hf_json_conversations(args.json_conversations, args.max_rows)
    elif args.parquet:
        rows = load_parquet(args.parquet, args.instruction_col, args.output_col,
                            args.input_col or None, args.max_rows)
    elif args.hf_dataset:
        rows = load_hf_csv(args.hf_dataset, args.hf_file,
                          args.instruction_col, args.input_col, args.output_col)
    else:
        rows = load_dolly()
    tokens_total = 0
    count = 0
    from bozkurt.dataset.vocab import BOS_ID, EOS_ID
    for row in rows:
        if not row["instruction"] or not row["response"]:
            continue
        ids = vocab.encode(format_row(row))
        if len(ids) < 8:
            continue
        # Dokuman sinirlari: completion-only maskesi BOS..EOS araliklarini kullanir.
        ids = [BOS_ID, *ids, EOS_ID]
        writer.add_document(np.asarray(ids, dtype=np.uint16))
        tokens_total += len(ids)
        count += 1
    writer.flush()
    print(json.dumps({"kayit": count, "token": tokens_total,
                      "shard": writer.index, "out": str(args.out)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
