"""Colab A100: v4'ten SFT (Dolly EN + Marian TR cevirisi), tek oturumda uctan uca.

Adimlar: Dolly-15k indir -> EN dokumanlari + TR cevirileri uret -> BTID shard'lara
tokenize et -> v4 slim uzerinden init-from ile SFT -> slim export + uretim problari.
Cikti: /content/bozkurt-50m-v4-sft-bf16.pt, /content/sft_eval.json.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

VOCAB_PATH = Path("/content/tokenizer_16k_v2.vocab")
INIT_CKPT = Path("/content/bozkurt-50m-v4-bf16.pt")
SFT_DATA = Path("/content/sftdata")
OUT_CKPT = Path("/content/checkpoints/bozkurt-50m-v4-sft.pt")
EPOCHS = 6


def pip_install(*pkgs: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def load_dolly() -> list[dict]:
    from huggingface_hub import hf_hub_download

    token_file = Path("/content/hf_token")
    token = token_file.read_text().strip() if token_file.exists() else None
    path = hf_hub_download(
        "databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl",
        repo_type="dataset", token=token)
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    print(f"dolly kayit: {len(rows)}", flush=True)
    return rows


def translate_all(texts: list[str], device) -> list[str]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    token_file = Path("/content/hf_token")
    token = token_file.read_text().strip() if token_file.exists() else None
    tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-tc-big-en-tr", token=token)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        "Helsinki-NLP/opus-mt-tc-big-en-tr", dtype=torch.bfloat16, token=token).to(device).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: list[str] = [""] * len(texts)
    batch_size = 24
    t0 = time.time()
    for start in range(0, len(order), batch_size):
        idxs = order[start:start + batch_size]
        batch = [texts[i][:2000] for i in idxs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=512).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=320, num_beams=4)
        decoded = tok.batch_decode(gen, skip_special_tokens=True)
        for i, text in zip(idxs, decoded):
            out[i] = text
        if start % (batch_size * 20) == 0:
            print(f"ceviri {start}/{len(texts)} ({time.time()-t0:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    print(f"ceviri tamamladi: {time.time()-t0:.0f}s", flush=True)
    return out


def build_docs(rows: list[dict], device) -> list[str]:
    def instr_block(row: dict) -> str:
        block = row["instruction"].strip()
        ctx = (row.get("context") or "").strip()
        if ctx:
            block += f"\n\n### Context:\n{ctx}"
        return block

    en_docs = [
        f"### Instruction:\n{instr_block(r)}\n\n### Response:\n{r['response'].strip()}"
        for r in rows
    ]
    flat: list[str] = []
    spans = []
    for r in rows:
        ctx = (r.get("context") or "").strip()
        items = [r["instruction"].strip()]
        if ctx:
            items.append(ctx[:1200])
        items.append(r["response"].strip()[:4000])
        spans.append((len(flat), len(items)))
        flat.extend(items)
    translated = translate_all(flat, device)
    tr_docs = []
    for r, (start, _n) in zip(rows, spans):
        instr = translated[start]
        cursor = start + 1
        ctx = (r.get("context") or "").strip()
        if ctx:
            instr += f"\n\n### Context:\n{translated[cursor]}"
            cursor += 1
        tr_docs.append(f"### Instruction:\n{instr}\n\n### Response:\n{translated[cursor]}")
    print(f"EN doc: {len(en_docs)}, TR doc: {len(tr_docs)}", flush=True)
    return en_docs + tr_docs


def write_dataset(docs: list[str]) -> int:
    import numpy as np

    from bozkurt.dataset import Vocab, fingerprint_of_vocab
    from bozkurt.dataset.btid import HEADER

    vocab = Vocab.load(VOCAB_PATH)
    fingerprint = fingerprint_of_vocab(VOCAB_PATH)
    SFT_DATA.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    buffer: list[np.ndarray] = []
    buffered = 0
    index = 0
    written = 0

    def flush() -> None:
        nonlocal index, written
        if not buffer:
            return
        body = np.concatenate(buffer).astype("<u2").tobytes()
        header = HEADER.pack(b"BTID", 2, 0, vocab.total_size, fingerprint)
        (SFT_DATA / f"shard_{index:05d}.btok").write_bytes(header + body)
        index += 1
        written += 1
        buffer.clear()

    for doc in docs:
        tokens = np.asarray(vocab.encode_document(doc), dtype=np.uint16)
        if tokens.shape[0] > 1536 or tokens.shape[0] < 8:
            continue
        buffer.append(tokens)
        buffered += int(tokens.shape[0])
        total_tokens += int(tokens.shape[0])
        if buffered >= 2_000_000:
            flush()
            buffered = 0
    flush()
    print(f"dataset: {written} shard, {total_tokens} token", flush=True)
    return total_tokens


def train_sft(total_tokens: int) -> None:
    steps = max(50, -(-EPOCHS * total_tokens // (32 * 512)))
    print(f"SFT adim: {steps} (epoch={EPOCHS})", flush=True)
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    cmd = [
        sys.executable, "-m", "bozkurt.train",
        "--data", str(SFT_DATA), "--output", str(OUT_CKPT),
        "--model-size", "50m", "--steps", str(steps),
        "--batch-size", "32", "--sequence-length", "512",
        "--learning-rate", "1e-4", "--warmup-steps", "30",
        "--hybrid-fp", "--optimizer", "normuon",
        "--muon-lr", "0.001", "--muon-ns", "cubic",
        "--compile", "--fused-ce",
        "--init-from", str(INIT_CKPT),
        "--eval-interval", "500", "--checkpoint-interval", "100000",
    ]
    log_path = Path("/content/sft_train.log")
    with open(log_path, "ab") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    metrics = OUT_CKPT.with_name(OUT_CKPT.stem + ".metrics.jsonl")
    vals = []
    if metrics.exists():
        for line in metrics.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("event") == "validation":
                vals.append((rec["step"], round(rec["validation_loss"], 4)))
    print(f"SFT rc={rc} validasyonlar={vals}", flush=True)
    if rc != 0:
        raise SystemExit(f"SFT basarisiz, log: {log_path}")


def export_and_eval() -> None:
    import torch

    from bozkurt.dataset import BOS_ID, EOS_ID, Vocab
    from bozkurt.evaluate import load_model
    from bozkurt.sample import decode_text

    payload = torch.load(OUT_CKPT, map_location="cpu", weights_only=True)
    slim_path = Path("/content/bozkurt-50m-v4-sft-bf16.pt")
    slim = {
        "model": {k: v.to(torch.bfloat16) for k, v in payload["model"].items()},
        "config": payload["config"],
        "step": payload["step"],
        "tokens_processed": payload["tokens_processed"],
        "vocab_fingerprint": payload.get("vocab_fingerprint"),
    }
    torch.save(slim, slim_path)
    print(f"slim yazildi: {slim_path}", flush=True)

    device = torch.device("cuda")
    vocab = Vocab.load(VOCAB_PATH)
    model, _ = load_model(slim_path, device)
    model.eval()
    probes = [
        "What is the capital of France?",
        "Türkiye'nin başkenti neresidir?",
        "2 + 2 kaç eder?",
        "Python'da liste nasıl oluşturulur? Kısa bir örnek ver.",
        "Write a one-sentence summary of why the sky is blue.",
        "Write a haiku about autumn leaves.",
        "Aşağıdaki cümleyi İngilizceye çevir: Hava bugün çok güzel.",
        "Explain photosynthesis in two sentences.",
    ]
    results = {}
    for prompt in probes:
        prompt_text = f"### Instruction:\n{prompt}\n\n### Response:\n"
        ids = torch.tensor([[BOS_ID, *vocab.encode(prompt_text)]],
                             dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=90, temperature=0.0)
        gen_ids = out[0, ids.shape[1]:].tolist()
        if EOS_ID in gen_ids:
            gen_ids = gen_ids[:gen_ids.index(EOS_ID)]
        answer = decode_text(vocab.decode_bytes(gen_ids)).strip()
        results[prompt] = answer
        print(f"SORU: {prompt}\nCEVAP: {answer[:400]!r}\n", flush=True)
    Path("/content/sft_eval.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


def ensure_code() -> None:
    if (ROOT / "src" / "bozkurt").exists():
        return
    import zipfile

    with zipfile.ZipFile("/content/bozkurt_test.zip") as archive:
        archive.extractall(ROOT)
    import importlib

    sys.path.insert(0, str(ROOT / "src"))
    importlib.invalidate_caches()
    print("kod zip'i acildi", flush=True)


def main() -> int:
    import torch

    ensure_code()
    for pkg in ("transformers", "liger-kernel"):
        probe = subprocess.run([sys.executable, "-c", f"import {pkg.split('-')[0]}"],
                               capture_output=True)
        if probe.returncode:
            print(f"{pkg} kuruluyor...", flush=True)
            pip_install(pkg)
    device = torch.device("cuda")
    cache = Path("/content/sft_docs.jsonl")
    if cache.exists():
        docs = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"cache'den doc: {len(docs)}", flush=True)
    else:
        rows = load_dolly()
        docs = build_docs(rows, device)
        cache.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs),
                         encoding="utf-8")
        print("doc cache yazildi", flush=True)
    total = write_dataset(docs)
    train_sft(total)
    export_and_eval()
    print("SFT_BLOKU_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
