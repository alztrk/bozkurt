"""1B checkpoint degerlendirmesi: BPB, uretim, gramer, temel bilgi/matematik/mantik/kod.

Base modeli SFT edilmis chatbot gibi degil, 'devam ettirici' olarak degerlendirir:
her probe bir prompt'a greedy/sampling devam uretir ve beklenen anahtar kelime
devamda geciyor mu diye bakar (yumusak esik, tek basina kesin olcu degil).

Kullanim:
    python scripts/colab_train/eval_model.py checkpoints/50m_pretrain.pt \
        --out data/notes/eval-1b.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from bozkurt.dataset import BOS_ID, Vocab, load_shards  # noqa: E402
from bozkurt.evaluate import load_model  # noqa: E402
from bozkurt.sample import decode_text  # noqa: E402

HOLDOUT = ROOT / "data" / "subsets_v7" / "holdout"
VOCAB = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"

PROMPTS = [
    ("TR bilgi", "Türkiye'nin başkenti"),
    ("TR devam", "Ayşe sabah erkenden kalktı ve"),
    ("TR soru", "Python'da bir liste nasıl oluşturulur? Örnek:"),
    ("EN bilgi", "The capital of France is"),
    ("EN devam", "Once upon a time, there was a young"),
    ("EN kod", "def fibonacci(n):"),
]

# (etiket, prompt, beklenen anahtar kelimeler, grup)
PROBES = [
    ("matematik toplama", "2 + 2 =", ["4"], "math"),
    ("matematik carpma", "7 * 8 =", ["56"], "math"),
    ("matematik cikarma", "10 - 3 =", ["7"], "math"),
    ("matematik bolme", "12 / 4 =", ["3"], "math"),
    ("bilgi TR", "Türkiye'nin başkenti", ["Ankara"], "knowledge"),
    ("bilgi EN", "The capital of France is", ["Paris"], "knowledge"),
    ("bilgi EN 2", "The largest planet in the solar system is", ["Jupiter"], "knowledge"),
    ("mantik", "If all cats are animals and Tom is a cat, then Tom is an", ["animal"], "logic"),
    ("mantik 2", "Ali is taller than Veli, Veli is taller than Can. The tallest is",
     ["Ali"], "logic"),
    ("kod", "def fibonacci(n):", ["return", "fib"], "code"),
    ("kod 2", "for i in range(10):", ["print"], "code"),
]


def doc_texts(directory: Path, vocab: Vocab, max_docs: int,
              max_chars: int = 1800) -> list[str]:
    texts: list[str] = []
    for shard in load_shards(directory)[:2]:
        for start, end in shard.document_spans():
            toks = [int(t) for t in shard.tokens[start:end] if int(t) != BOS_ID]
            if len(toks) < 40:
                continue
            text = decode_text(vocab.decode_bytes(toks))[:max_chars].strip()
            if len(text) >= 200:
                texts.append(text)
            if len(texts) >= max_docs:
                break
        shard.close()
        if len(texts) >= max_docs:
            break
    return texts


def bpb(model, vocab: Vocab, texts: list[str], device) -> float:
    nats = 0.0
    nbytes = 0
    for text in texts:
        ids = torch.tensor([[BOS_ID, *vocab.encode(text)]], dtype=torch.long, device=device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(ids)
        nats += float(cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="sum"))
        nbytes += len(text.encode("utf-8"))
    return nats / math.log(2) / max(nbytes, 1)


def mean_nll(model, vocab: Vocab, text: str, device) -> float:
    ids = torch.tensor([[BOS_ID, *vocab.encode(text)]], dtype=torch.long, device=device)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        logits = model(ids)
    return float(cross_entropy(logits[0, :-1].float(), ids[0, 1:], reduction="sum")) / (
        ids.shape[1] - 1)


def generate(model, vocab: Vocab, prompt: str, device, max_new_tokens: int = 48,
             temperature: float = 0.0, top_k: int | None = None, seed: int = 0) -> str:
    torch.manual_seed(seed)
    ids = torch.tensor([[BOS_ID, *vocab.encode(prompt)]], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens,
                             temperature=temperature, top_k=top_k)
    return decode_text(vocab.decode_bytes(out[0, ids.shape[1]:].tolist()))


def main() -> int:
    parser = argparse.ArgumentParser(description="Checkpoint degerlendirmesi.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=HOLDOUT)
    parser.add_argument("--vocab", type=Path, default=VOCAB)
    parser.add_argument("--docs-per-group", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    device = torch.device(args.device)
    vocab = Vocab.load(args.vocab)
    model, payload = load_model(args.checkpoint, device)
    print(f"model yuklendi: adim {payload.get('step')} token {payload.get('tokens_processed')}")

    result: dict = {"checkpoint": str(args.checkpoint),
                    "step": payload.get("step"),
                    "tokens_processed": payload.get("tokens_processed"),
                    "bpb": {}, "generation": {}, "grammar": {}, "probes": {}}

    for group in sorted(args.data.rglob("*")):
        if not group.is_dir() or not any(group.glob("*.btok")):
            continue
        texts = doc_texts(group, vocab, args.docs_per_group)
        if not texts:
            continue
        key = f"{group.parent.name}/{group.name}"
        result["bpb"][key] = round(bpb(model, vocab, texts, device), 4)
        print(f"bpb {key}: {result['bpb'][key]} ({len(texts)} doc)")

    for label, prompt in PROMPTS:
        greedy = generate(model, vocab, prompt, device)
        sampled = generate(model, vocab, prompt, device, temperature=0.8, top_k=50, seed=1)
        result["generation"][label] = {"greedy": greedy, "sampled": sampled}
        print(f"[{label}] {prompt!r} -> {greedy[:80]!r}")

    # gramer tercihi: dogru cumlenin NLL'i bozuktan dusuk olmali
    from importlib import import_module
    sys.path.insert(0, str(ROOT / "scripts"))
    pairs = import_module("ref_benchmark").GRAMMAR_PAIRS
    correct = 0
    details = []
    for good, bad in pairs:
        g, b = mean_nll(model, vocab, good, device), mean_nll(model, vocab, bad, device)
        ok = g < b
        correct += int(ok)
        details.append({"good": good, "bad": bad, "ok": ok})
    result["grammar"] = {"accuracy": round(correct / len(pairs), 3),
                         "correct": correct, "total": len(pairs), "details": details}
    print(f"gramer: {correct}/{len(pairs)} = {result['grammar']['accuracy']}")

    for label, prompt, expected, group in PROBES:
        text = generate(model, vocab, prompt, device, max_new_tokens=24)
        hit = any(word.lower() in text.lower() for word in expected)
        result["probes"][label] = {"group": group, "prompt": prompt, "expected": expected,
                                  "output": text, "hit": hit}
        print(f"probe [{group}] {label}: {'TUTTU' if hit else '-'} {text[:60]!r}")

    hits = sum(int(p["hit"]) for p in result["probes"].values())
    result["probe_summary"] = {"hits": hits, "total": len(PROBES)}

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"sonuc: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
