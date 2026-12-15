"""Duzeltilmis MC puanlama testi (CPU): joint encoding, mean ve sum logprob.

Eski (v1) yontem prompt ve secenegi ayri kodluyordu: 'Cevap:' + '4' —
dogal metindeki 'Cevap: 4' birlesmesi (bosluk+rakam tokeni) hic gorunmuyordu.
Bu betik ayni 60 soruyu (a) ekli (joint, bosluklu) ortalama, (b) ekli toplam
ve (c) eski yontemle puanlar; skorlar yan yana yazilir.
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path("/content/bozkurt_test")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from torch.nn.functional import log_softmax

torch.set_num_threads(4)

from colab_v5_mc_eval import ITEMS  # noqa: E402


def main() -> int:
    from bozkurt.dataset import BOS_ID, Vocab
    from bozkurt.evaluate import load_model

    ckpt = os.environ.get("MC_CKPT", "/content/bozkurt-150m-v5-bf16.pt")
    out_path = os.environ.get("MC_OUT", "/content/v5_mc_eval_v2.json")
    vocab = Vocab.load("/content/tokenizer_16k_v2.vocab")
    model, payload = load_model(ckpt, torch.device("cpu"))
    model.eval()

    def continuation_scores(prompt: str, option: str):
        """(joint_mean, joint_sum) — prompt+option birlikte kodlanir."""
        p_ids = [BOS_ID, *vocab.encode(prompt + " ")]
        full = [BOS_ID, *vocab.encode(prompt + " " + option)]
        if full[:len(p_ids)] != p_ids:  # BPE sinir kaymasi: guvenli geri dusus
            p_ids = full[:-len(vocab.encode(option))]
        input_ids = torch.tensor([full], dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids)[0, len(p_ids) - 1:-1].float()
        targets = torch.tensor(full[len(p_ids):], dtype=torch.long)
        if targets.numel() == 0:
            return (0.0, 0.0)
        lp = log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        return float(lp.mean()), float(lp.sum())

    results, totals = {}, {"joint_mean": 0, "joint_sum": 0}
    n_all = 0
    for cat, items in ITEMS.items():
        block = {"joint_mean": 0, "joint_sum": 0, "items": []}
        for prompt, options, answer in items:
            pairs = [continuation_scores(prompt, o) for o in options]
            rec = {"prompt": prompt, "options": options, "answer": answer}
            for name, k in (("joint_mean", 0), ("joint_sum", 1)):
                chosen = max(range(len(options)), key=lambda i: pairs[i][k])
                rec[name + "_chosen"] = chosen
                rec[name + "_correct"] = chosen == answer
                block[name] += int(chosen == answer)
                totals[name] += int(chosen == answer)
            block["items"].append(rec)
            n_all += 1
        results[cat] = block
        print(f"{cat}: mean={block['joint_mean']}/{len(items)} sum={block['joint_sum']}/{len(items)}", flush=True)
    meta = {"checkpoint": ckpt, "step": payload.get("step"), "total": n_all, **totals,
            "results": results}
    Path(out_path).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"MCv2 TOPLAM: mean={totals['joint_mean']}/{n_all} sum={totals['joint_sum']}/{n_all}", flush=True)
    print("MCV2_TAMAM", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
