"""Colab A100: v4 slim checkpoint degerlendirmesi (holdout kategorileri + TR gramer + uretim).

On kosul: /content/bozkurt-50m-v4-bf16.pt, /content/holdout.packed (varsa acilir),
/content/data50m4 (sozluk ayni), kod /content/bozkurt_test.
Sonuclar /content/v4_eval.json dosyasina da yazilir.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import torch

CKPT = Path("/content/bozkurt-50m-v4-bf16.pt")
HOLDOUT = Path("/content/holdout")
PACKED = Path("/content/holdout.packed")
VOCAB = Path("/content/tokenizer_16k_v2.vocab")


def ensure_holdout() -> None:
    if HOLDOUT.exists() and list(HOLDOUT.rglob("*.btok")):
        return
    if PACKED.exists():
        print("holdout aciliyor...", flush=True)
        env = dict(__import__("os").environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts/unpack_dataset.py"),
             str(PACKED), "--output", str(HOLDOUT)],
            env=env, text=True, capture_output=True,
        )
        print(proc.stdout[-500:], flush=True)
        if proc.returncode:
            raise SystemExit(f"unpack basarisiz: {proc.stderr[-1000:]}")


def main() -> int:
    ensure_holdout()
    from bozkurt.dataset import BOS_ID, TokenBatcher, Vocab, load_shards
    from bozkurt.evaluate import load_model
    from bozkurt.sample import decode_text
    from bozkurt.train import chunked_cross_entropy

    import ref_benchmark as rb

    device = torch.device("cuda")
    vocab = Vocab.load(VOCAB)
    model, _payload = load_model(CKPT, device)
    model.eval()

    results: dict = {"categories": {}, "grammar": None, "generation": {}}

    # --- holdout kategori kayiplari (eval_categories ile ayni protokol) ---
    shards = load_shards(HOLDOUT)
    groups: dict[tuple[str, str], list] = {}
    for shard in shards:
        relative = shard.path.relative_to(HOLDOUT)
        lang = relative.parts[0] if len(relative.parts) >= 2 else "und"
        cat = relative.parts[1] if len(relative.parts) >= 3 else "general"
        groups.setdefault((lang, cat), []).append(shard)
    for (lang, cat), group_shards in sorted(groups.items()):
        try:
            batcher = TokenBatcher(group_shards, 2048, 4, mode="document", seed=2026 + 2048)
        except ValueError as exc:
            print(f"{lang}/{cat}: ATLANDI ({exc})", flush=True)
            continue
        total = torch.zeros((), device=device)
        with torch.no_grad():
            for _ in range(8):
                inputs, targets = batcher.next_batch()
                inputs, targets = inputs.to(device), targets.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = chunked_cross_entropy(model(inputs), targets)
                total = total + loss.detach()
        avg = float(total.item()) / 8
        results["categories"][f"{lang}/{cat}"] = round(avg, 4)
        print(f"{lang}/{cat}: loss={avg:.4f} ppl={math.exp(avg):.2f}", flush=True)
    for shard in shards:
        shard.close()

    # --- TR gramer (107 cift) ---
    grammar = rb.grammar_accuracy(lambda t: rb.ours_mean_nll(model, vocab, t, device))
    results["grammar"] = {"correct": grammar["correct"], "total": grammar["total"],
                          "accuracy": grammar["accuracy"],
                          "failed": [d["good"] for d in grammar["details"] if not d["ok"]]}
    print(f"GRAMER: {grammar['correct']}/{grammar['total']} ({grammar['accuracy']})", flush=True)

    # --- uretim problari (greedy) ---
    for label, prompt in rb.PROMPTS:
        ids = torch.tensor([[BOS_ID, *vocab.encode(prompt)]],
                             dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=40, temperature=0.0)
        gen = out[0, ids.shape[1]:].tolist()
        text = decode_text(vocab.decode_bytes(out[0].tolist()))
        results["generation"][label] = {"text": text[:300], **rb.repeat_metrics(gen)}
        print(f"[{label}] {text[:220]!r} repeat4={rb.repeat_metrics(gen)['repeat4']}", flush=True)

    Path("/content/v4_eval.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("EVAL_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
