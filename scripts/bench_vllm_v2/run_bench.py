"""Bozkurt vLLM benchmark v2: orkestratör.

v1'e gore yenilikler:
- Bootstrap %95 guven araliklari (kategori bazli) ve yayilmis toplam GA.
- Sans normalizasyonu: ham puan ile birlikte (puan - sans) / (100 - sans).
- Ayni seed'le tekrar kosusu (``--repeat``, varsayilan 2): kosular arasi fark
  "gurultu tabani" olarak raporlanir; vLLM cekirdek gurultusu ~1e-3 nat/token.
- MC maddelerinde konum dengeli secenekler, ilk-token dogrulugu ve MRR.
- Baglam testi: coklu igne, bas/orta/son, 512/1024/2048 toplam istem uzunlugu.
- Dil modelleme: 16 belge, dil ve kategori kirilimi; istege bagli native eval
  (scripts/colab_train/eval_model.py ciktisi) ile capraz tutarlilik notu.
- Uretim: yalniz tekrar degil; entropi, sikistirma orani, TR ek uyumu.
- Surec: gercek throughput (istemci + vLLM /metrics sayaclari), JSON sema
  surumu, kategori hatasinda temiz toparlanma ve kismi kayit.

Kullanim (WSL, vLLM sunucusu ayaktayken):
    python scripts/bench_vllm_v2/run_bench.py \
        --base-url http://localhost:8000 --model bozkurt-50m \
        --out runs/bench_vllm_v2/bench-50m
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_tasks as T  # noqa: E402
import scoring as S  # noqa: E402
from client import BOS_ID, EOS_ID, PAD_ID, VLLMClient, server_throughput  # noqa: E402

WEIGHTS = {
    "language_modeling": 20,
    "grammar": 15,
    "knowledge": 15,
    "math": 10,
    "logic": 10,
    "code": 10,
    "generation": 10,
    "context": 5,
    "instruction_format": 5,
}

NEAR_TIE = 0.01  # nat/token; vLLM sayisal gurultusunun (~1e-3) yaklasik 10 kati


# --- yardimcilar -------------------------------------------------------------


def ids_with_bos(vocab, text: str) -> list[int]:
    return [BOS_ID, *vocab.encode(text)]


def decode_tokens(vocab, ids: list[int]) -> str:
    data = vocab.decode_bytes([i for i in ids if i not in (EOS_ID, PAD_ID)])
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        if "unexpected end of data" in error.reason and error.start >= len(data) - 3:
            return data[: error.start].decode("utf-8")
        return data.decode("utf-8", errors="replace")


def chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def group_accuracy(items: list[dict], key: str, field: str = "correct") -> dict:
    groups: dict[str, list[bool]] = {}
    for item in items:
        groups.setdefault(str(item.get(key, "?")), []).append(bool(item[field]))
    return {name: {"accuracy": round(sum(values) / len(values), 4), "n": len(values)}
            for name, values in sorted(groups.items())}


def percentile_summary(values: list[float]) -> dict:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "mean": round(sum(ordered) / len(ordered), 4),
        "median": round(ordered[len(ordered) // 2], 4),
        "min": round(ordered[0], 4),
        "max": round(ordered[-1], 4),
    }


# --- MC puanlama -------------------------------------------------------------


def mc_item(client: VLLMClient, vocab, item: dict) -> dict:
    """Tek bir MC maddesini NLL ile puanlar.

    Her secenek ``soru + "\\n" + secenek`` olarak ayri ayri puanlanir; secenegin
    listedeki konumu NLL'i etkilemez (bagimsiz istemler). Yine de gorev setinde
    dogru cevap konumu dengelidir.
    """
    prefix = ids_with_bos(vocab, item["question"] + "\n")
    prompts = [prefix + vocab.encode(choice) for choice in item["choices"]]
    scored = client.score(prompts, starts=[len(prefix)] * len(prompts))
    means = [s["nll"] / max(s["tokens"], 1) for s in scored]
    firsts = [s["first_token_nll"] if s["first_token_nll"] is not None else float("inf")
              for s in scored]
    order = sorted(range(len(means)), key=lambda i: (means[i], i))
    first_order = sorted(range(len(firsts)), key=lambda i: (firsts[i], i))
    answer = int(item["answer"])
    margin = (means[order[1]] - means[order[0]]) if len(order) > 1 else 0.0
    return {
        "id": item["id"],
        "lang": item.get("lang"),
        "cat": item.get("cat"),
        "correct": order[0] == answer,
        "correct_first_token": first_order[0] == answer,
        "predicted": order[0],
        "predicted_first_token": first_order[0],
        "answer": answer,
        "rank": order.index(answer) + 1,
        "margin": round(margin, 6),
        "near_tie": margin < NEAR_TIE,
        "missing": sum(s["missing"] for s in scored),
        "mean_nll": [round(m, 6) for m in means],
    }


def summarize_mc(name: str, items: list[dict], weight: int, chance: float,
                 n_boot: int, seed: int) -> dict:
    n = len(items)
    correct = sum(1 for item in items if item["correct"])
    correct_first = sum(1 for item in items if item["correct_first_token"])
    accuracy = correct / n if n else 0.0
    accuracy_first = correct_first / n if n else 0.0
    mrr = S.mean([1.0 / item["rank"] for item in items])
    ci = S.bootstrap_mean_ci([1.0 if item["correct"] else 0.0 for item in items],
                             n_boot=n_boot, seed=seed)
    metrics = {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": n,
        "ci95_score": None if ci is None else [round(ci[0] * 100, 2), round(ci[1] * 100, 2)],
        "wilson95": None if not n else [round(v * 100, 2)
                                       for v in S.wilson_interval(correct, n)],
        "accuracy_first_token": round(accuracy_first, 4),
        "mrr": round(mrr, 4),
        "near_ties": sum(1 for item in items if item["near_tie"]),
        "margin": percentile_summary([item["margin"] for item in items]),
        "missing_tokens": sum(item["missing"] for item in items),
        "per_lang": group_accuracy(items, "lang"),
        "per_cat": group_accuracy(items, "cat"),
    }
    return S.finalize_category(name, accuracy * 100, weight, chance, metrics,
                               items=items, n=n)


# --- kategoriler -------------------------------------------------------------


def category_language_modeling(client: VLLMClient, vocab, n_boot: int,
                               seed: int) -> dict:
    docs = T.BPB_TEXTS
    prompts = [ids_with_bos(vocab, doc["text"]) for doc in docs]
    scored = client.score(prompts, starts=[1] * len(prompts))
    per_doc = []
    for doc, ids, result in zip(docs, prompts, scored):
        bits = result["nll"] / math.log(2)
        nbytes = len(doc["text"].encode("utf-8"))
        tokens = max(result["tokens"], 1)
        per_doc.append({
            "id": doc["id"], "lang": doc["lang"], "cat": doc["cat"],
            "tokens": result["tokens"], "bytes": nbytes,
            "bits": round(bits, 4), "bpb": round(bits / nbytes, 4),
            "ppl_token": round(math.exp(result["nll"] / tokens), 3),
            "missing": result["missing"],
        })

    def aggregate(group_docs: list[dict]) -> dict:
        bits = sum(doc["bits"] for doc in group_docs)
        nbytes = sum(doc["bytes"] for doc in group_docs)
        bpb = bits / nbytes if nbytes else float("nan")
        ci = S.bootstrap_ratio_ci([doc["bits"] for doc in group_docs],
                                  [doc["bytes"] for doc in group_docs],
                                  n_boot=n_boot, seed=seed)
        return {
            "bpb": round(bpb, 4),
            "ci95_bpb": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
            "score": round(S.bpb_score(bpb), 2),
            "docs": len(group_docs),
            "bytes": nbytes,
        }

    by_lang = {lang: aggregate([d for d in per_doc if d["lang"] == lang])
               for lang in sorted({d["lang"] for d in per_doc})}
    by_cat = {cat: aggregate([d for d in per_doc if d["cat"] == cat])
              for cat in sorted({d["cat"] for d in per_doc})}
    overall = aggregate(per_doc)
    metrics = {
        "mean_bpb": overall["bpb"],
        "ci95_bpb": overall["ci95_bpb"],
        "ci95_score": None if overall["ci95_bpb"] is None else [
            round(S.bpb_score(overall["ci95_bpb"][1]), 2),
            round(S.bpb_score(overall["ci95_bpb"][0]), 2),
        ],
        "bpb_mapping": "100 puan: <= 1.5 bpb, 0 puan: >= 8.0 bpb (tekduze bayt tabani)",
        "per_lang": by_lang,
        "per_cat": by_cat,
        "docs": len(per_doc),
        "missing_tokens": sum(doc["missing"] for doc in per_doc),
        "note": ("Native eval (scripts/colab_train/eval_model.py) holdout shard'larinda "
                 "bf16 autocast ile BPB olcer; buradaki mutlak degerler farkli metin ve "
                 "cekirdek nedeniyle birebir karsilastirilamaz. Yalnizca TR/EN sirasi ve "
                 "checkpoint'ler arasi trend tutarliligi anlamlidir."),
    }
    return S.finalize_category("language_modeling", overall["score"],
                               WEIGHTS["language_modeling"], 0.0, metrics,
                               items=per_doc, n=len(per_doc))


def category_grammar(client: VLLMClient, vocab, n_boot: int, seed: int) -> dict:
    pairs = T.GRAMMAR_PAIRS
    prompts, meta = [], []
    for pair in pairs:
        prompts.append(ids_with_bos(vocab, pair["good"]))
        prompts.append(ids_with_bos(vocab, pair["bad"]))
        meta.append(pair)
    scored = []
    for chunk in chunks(prompts, 64):
        results = client.score(chunk, starts=[1] * len(chunk))
        for ids, result in zip(chunk, results):
            scored.append({"mean_nll": result["nll"] / max(result["tokens"], 1),
                           "missing": result["missing"]})
    items = []
    for index, pair in enumerate(meta):
        good, bad = scored[2 * index], scored[2 * index + 1]
        margin = bad["mean_nll"] - good["mean_nll"]  # pozitif: dogru cumle daha olasi
        items.append({
            "id": pair["id"], "lang": pair["lang"], "cat": pair["cat"],
            "good": pair["good"], "bad": pair["bad"],
            "margin": round(margin, 6), "correct": margin > 0,
            "near_tie": abs(margin) < NEAR_TIE, "missing": good["missing"] + bad["missing"],
        })
    n = len(items)
    correct = sum(1 for item in items if item["correct"])
    accuracy = correct / n if n else 0.0
    ci = S.bootstrap_mean_ci([1.0 if item["correct"] else 0.0 for item in items],
                             n_boot=n_boot, seed=seed)
    margins = [item["margin"] for item in items]
    metrics = {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": n,
        "ci95_score": None if ci is None else [round(ci[0] * 100, 2), round(ci[1] * 100, 2)],
        "wilson95": None if not n else [round(v * 100, 2)
                                       for v in S.wilson_interval(correct, n)],
        "margin": percentile_summary(margins),
        "near_ties": sum(1 for item in items if item["near_tie"]),
        "missing_tokens": sum(item["missing"] for item in items),
        "per_lang": group_accuracy(items, "lang"),
        "per_cat": group_accuracy(items, "cat"),
    }
    return S.finalize_category("grammar", accuracy * 100, WEIGHTS["grammar"], 50.0,
                               metrics, items=items, n=n)


def category_mc(client: VLLMClient, vocab, name: str, task_items: list[dict],
                weight: int, n_boot: int, seed: int) -> dict:
    items = [mc_item(client, vocab, item) for item in task_items]
    return summarize_mc(name, items, weight, 25.0, n_boot, seed)


def category_code(client: VLLMClient, vocab, n_boot: int, seed: int) -> dict:
    mc = category_mc(client, vocab, "code", T.CODE, WEIGHTS["code"], n_boot, seed)
    prompts = [ids_with_bos(vocab, item["prompt"]) for item in T.CODE]
    generated = client.generate(prompts, max_tokens=1)
    top1, details = 0, []
    for item, ids in zip(T.CODE, generated):
        expected_first = vocab.encode(item["expected"])[0]
        got = ids[0] if ids else None
        # Bastaki bosluk yok sayilir: "return " sonrasi model " n" uretebilir,
        # bu "n" ile ayni devam sayilir (token siniri artefakti).
        expected_text = decode_tokens(vocab, [expected_first]).lstrip()
        got_text = decode_tokens(vocab, [got]).lstrip() if got is not None else ""
        ok = got_text == expected_text
        top1 += ok
        details.append({
            "id": item["id"], "expected_token": expected_first, "got_token": got,
            "expected_text": decode_tokens(vocab, [expected_first]),
            "got_text": decode_tokens(vocab, [got]) if got is not None else "",
            "ok": ok,
        })
    mc["metrics"]["top1_first_token"] = round(top1 / len(T.CODE), 4)
    mc["metrics"]["top1_chance_note"] = (
        "Sozlukte rastgele tek token ~1/16384; MC sansi %25. Ilk-token isabeti "
        "MC puanindan bagimsiz bir sinyaldir.")
    mc["code_top1"] = details
    return mc


def category_generation(client: VLLMClient, vocab, n_boot: int, seed: int,
                        max_tokens: int = 32) -> dict:
    prompts = [ids_with_bos(vocab, item["prompt"]) for item in T.GENERATION_PROMPTS]
    generated = client.generate(prompts, max_tokens=max_tokens)
    items = []
    for task, ids in zip(T.GENERATION_PROMPTS, generated):
        text = decode_tokens(vocab, ids)
        metrics = S.generation_metrics(ids, text)
        items.append({
            "id": task["id"], "lang": task["lang"], "prompt": task["prompt"],
            "generated": text, "prompt_score": round(S.generation_prompt_score(metrics), 2),
            **metrics,
        })
    scores = [item["prompt_score"] for item in items]
    ci = S.bootstrap_mean_ci(scores, n_boot=n_boot, seed=seed)
    tr_items = [item for item in items if item["lang"] == "tr"]
    checked = sum(item["tr_suffix"]["checked"] for item in tr_items)
    violations = sum(item["tr_suffix"]["violations"] for item in tr_items)
    metrics = {
        "mean_prompt_score": round(S.mean(scores), 2),
        "ci95_score": None if ci is None else [round(ci[0], 2), round(ci[1], 2)],
        "mean_distinct1": round(S.mean([item["distinct1"] for item in items]), 4),
        "mean_distinct2": round(S.mean([item["distinct2"] for item in items]), 4),
        "mean_repeat4": round(S.mean([item["repeat4"] for item in items]), 4),
        "mean_entropy_norm": round(S.mean([item["entropy_norm"] for item in items]), 4),
        "mean_compression_ratio": round(
            S.mean([item["compression_ratio"] for item in items]), 4),
        "empty_rate": round(S.mean([1.0 if item["empty"] else 0.0 for item in items]), 4),
        "tr_suffix_violation_rate": round(violations / checked, 4) if checked else None,
        "tr_suffix_checked": checked,
        "per_lang": {
            lang: round(S.mean([i["prompt_score"] for i in items if i["lang"] == lang]), 2)
            for lang in sorted({i["lang"] for i in items})},
        "note": ("Puan dejenerasyonu olcer, akiciligi degil: rastgele token dizisi de "
                 "yuksek distinct/entropi alir. Sans seviyesi anlamsizdir."),
    }
    return S.finalize_category("generation", S.mean(scores),
                               WEIGHTS["generation"], None, metrics, items=items, n=len(items))


def build_context(vocab, total_tokens: int, needles: list[tuple[float, str]],
                  question: str, choice_texts: list[str],
                  max_model_len: int) -> tuple[list[int], list[dict], int]:
    """Dolgu + coklu igne baglami kurar.

    ``needles``: (fraksiyon, igne metni) listesi. Toplam istem uzunlugu
    (BOS + baglam + soru + en uzun secenek) ``total_tokens``i asmaz ve
    ``max_model_len`` ile sinirlanir. Doner: (baglam id'leri, yerlestirme
    bilgileri, toplam istem token sayisi).
    """
    filler: list[int] = []
    for paragraph in T.CONTEXT_FILLER_PARAGRAPHS:
        filler.extend(vocab.encode(paragraph + " "))
    question_ids = vocab.encode("\n" + question + "\n")
    max_choice = max((len(vocab.encode(c)) for c in choice_texts), default=1)
    needle_ids = [vocab.encode(text) for _, text in needles]
    reserved = 1 + len(question_ids) + max_choice + 2 + sum(len(ids) for ids in needle_ids)
    budget = max(min(total_tokens, max_model_len) - reserved, 64)
    sequence = [filler[i % len(filler)] for i in range(budget)]
    placements = []
    offset = 0
    # Bastan sona yerlestir; her ekleme sonraki konumlari kaydirir, offset bunu telafi eder.
    for (fraction, text), ids in sorted(zip(needles, needle_ids), key=lambda pair: pair[0][0]):
        position = int(fraction * budget) + offset
        position = max(2, min(position, len(sequence) - len(ids) - 2))
        sequence = sequence[:position] + ids + sequence[position:]
        placements.append({"fraction": fraction, "needle": text, "position": position,
                           "tokens": len(ids)})
        offset += len(ids)
    placements.sort(key=lambda p: p["position"])
    prompt_tokens = 1 + len(sequence) + len(question_ids) + max_choice
    return sequence, placements, prompt_tokens


def _context_position_label(fraction: float) -> str:
    if fraction < 0.34:
        return "bas"
    if fraction < 0.67:
        return "orta"
    return "son"


def _distance_bucket(distance: int) -> str:
    if distance < 256:
        return "<256"
    if distance < 768:
        return "256-768"
    return ">=768"


def category_context(client: VLLMClient, vocab, n_boot: int, seed: int,
                     lengths: list[int], max_model_len: int) -> dict:
    lengths = sorted({int(length) for length in lengths if int(length) > 0})
    code_choices_all = [needle["code"] for needle in T.CONTEXT_NEEDLES]
    items = []
    for length_index, length in enumerate(lengths):
        # Tek igne: bas/orta/son konum karsilastirmasi.
        for position_index, (label, fraction) in enumerate(T.CONTEXT_SINGLE_POSITIONS):
            needle = T.CONTEXT_NEEDLES[(length_index + position_index) % len(T.CONTEXT_NEEDLES)]
            other_codes = [c for c in code_choices_all if c != needle["code"]][:3]
            choices = [needle["code"], *other_codes]
            question = "Gizli kod nedir?"
            sequence, placements, prompt_tokens = build_context(
                vocab, length, [(fraction, T.CONTEXT_NEEDLE_TEMPLATE.format(**needle))],
                question, choices, max_model_len)
            items.append(_context_item(client, vocab, {
                "length": length, "mode": "single", "position": label,
                "fraction": fraction, "needle_count": 1,
                "target_city": needle["city"], "target_code": needle["code"],
                "question": question, "choices": choices,
                "sequence": sequence, "placements": placements,
                "prompt_tokens": prompt_tokens,
            }))
        # Coklu igne: 3 igne; her hedef icin o ignenin sehrinin kodu sorulur.
        base = (length_index * 2) % len(T.CONTEXT_NEEDLES)
        needles = [T.CONTEXT_NEEDLES[(base + i) % len(T.CONTEXT_NEEDLES)]
                   for i in range(T.CONTEXT_MULTI_COUNT)]
        needle_specs = [(fraction, T.CONTEXT_NEEDLE_TEMPLATE.format(**needle))
                        for fraction, needle in zip(T.CONTEXT_MULTI_POSITIONS, needles)]
        for target in needles:
            other_codes = [n["code"] for n in T.CONTEXT_NEEDLES
                           if n["code"] != target["code"]][:3]
            choices = [target["code"], *other_codes]
            question = f"Gizli şehir: {target['city']}. Bu şehrin gizli kodu nedir?"
            sequence, placements, prompt_tokens = build_context(
                vocab, length, needle_specs, question, choices, max_model_len)
            items.append(_context_item(client, vocab, {
                "length": length, "mode": "multi", "position": None,
                "fraction": None, "needle_count": len(needles),
                "target_city": target["city"], "target_code": target["code"],
                "question": question, "choices": choices,
                "sequence": sequence, "placements": placements,
                "prompt_tokens": prompt_tokens,
            }))

    # Konum etiketi: tek ignede dogrudan; coklu ignede hedef ignenin fraksiyonu.
    for item in items:
        if item["position"] is None:
            target = next(p for p in item["placements"]
                          if item["target_code"] in p["needle"])
            item["position"] = _context_position_label(target["fraction"])
            item["distance"] = len(item["_sequence"]) - target["position"]
        else:
            target = item["placements"][0]
            item["distance"] = len(item["_sequence"]) - target["position"]

    def rate(group: list[dict]) -> dict:
        if not group:
            return {"accuracy": None, "n": 0}
        return {"accuracy": round(sum(i["correct"] for i in group) / len(group), 4),
                "n": len(group)}

    correct = sum(1 for item in items if item["correct"])
    accuracy = correct / len(items) if items else 0.0
    ci = S.bootstrap_mean_ci([1.0 if item["correct"] else 0.0 for item in items],
                             n_boot=n_boot, seed=seed)
    metrics = {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": len(items),
        "ci95_score": None if ci is None else [round(ci[0] * 100, 2), round(ci[1] * 100, 2)],
        "per_length": {str(length): rate([i for i in items if i["length"] == length])
                       for length in lengths},
        "per_position": {label: rate([i for i in items if i["position"] == label])
                         for label in ("bas", "orta", "son")},
        "per_needle_count": {"single": rate([i for i in items if i["needle_count"] == 1]),
                             "multi": rate([i for i in items if i["needle_count"] > 1])},
        "per_distance": {bucket: rate([i for i in items
                                       if _distance_bucket(i["distance"]) == bucket])
                         for bucket in ("<256", "256-768", ">=768")},
        "max_prompt_tokens": max((i["prompt_tokens"] for i in items), default=0),
        "missing_tokens": sum(i["missing"] for i in items),
        "note": ("Tek igne: konum etkisi. Coklu igne: hedef ignenin kendi kodunu "
                 "diger ignelerin kodlarindan ayirt etme. Secenek NLL'i ile puanlanir."),
    }
    for item in items:
        item.pop("_sequence", None)
    return S.finalize_category("context", accuracy * 100, WEIGHTS["context"], 25.0,
                               metrics, items=items, n=len(items))


def _context_item(client: VLLMClient, vocab, spec: dict) -> dict:
    sequence = spec.pop("sequence")
    prefix = [BOS_ID] + sequence + vocab.encode("\n" + spec["question"] + "\n")
    prompts = [prefix + vocab.encode(choice) for choice in spec["choices"]]
    scored = client.score(prompts, starts=[len(prefix)] * len(prompts))
    means = [s["nll"] / max(s["tokens"], 1) for s in scored]
    order = sorted(range(len(means)), key=lambda i: (means[i], i))
    answer = 0  # dogru secenek her zaman ilk yazilir, sonra NLL ile secilir
    margin = (means[order[1]] - means[order[0]]) if len(order) > 1 else 0.0
    return {
        **spec,
        "_sequence": sequence,
        "correct": order[0] == answer,
        "predicted": order[0],
        "answer": answer,
        "margin": round(margin, 6),
        "near_tie": margin < NEAR_TIE,
        "missing": sum(s["missing"] for s in scored),
        "mean_nll": [round(m, 6) for m in means],
    }


def chance_for_check(vocab, pattern: str) -> float:
    """Rastgele tek tokenin bicim kontrolunu gecme olasiligi (sozluk uzerinden)."""
    regex = re.compile(pattern)
    hits = 0
    total = vocab.total_size - 260
    for token in range(260, vocab.total_size):
        if regex.search(decode_tokens(vocab, [token])):
            hits += 1
    return hits / total if total > 0 else 0.0


def category_instruction(client: VLLMClient, vocab, n_boot: int, seed: int) -> dict:
    prompts = [ids_with_bos(vocab, item["prompt"]) for item in T.INSTRUCTION]
    generated = client.generate(prompts, max_tokens=8)
    cache: dict[str, float] = {}
    items = []
    for task, ids in zip(T.INSTRUCTION, generated):
        text = decode_tokens(vocab, ids)
        if task["check"] not in cache:
            cache[task["check"]] = chance_for_check(vocab, task["check"])
        items.append({
            "id": task["id"], "lang": task["lang"], "desc": task["desc"],
            "prompt": task["prompt"], "generated": text, "check": task["check"],
            "ok": bool(re.search(task["check"], text)),
            "chance": round(cache[task["check"]], 4),
        })
    passed = sum(1 for item in items if item["ok"])
    chance = S.mean([item["chance"] for item in items]) * 100
    accuracy = passed / len(items) if items else 0.0
    ci = S.bootstrap_mean_ci([1.0 if item["ok"] else 0.0 for item in items],
                             n_boot=n_boot, seed=seed)
    metrics = {
        "passed": passed,
        "total": len(items),
        "accuracy": round(accuracy, 4),
        "ci95_score": None if ci is None else [round(ci[0] * 100, 2), round(ci[1] * 100, 2)],
        "mean_task_chance": round(chance, 2),
        "easy_tasks_chance_gt_90": sum(1 for item in items if item["chance"] > 0.9),
        "per_lang": group_accuracy(items, "lang", field="ok"),
        "note": ("Kontroller heuristiktir; sans, sozlukteki tek tokenlerin regex'i "
                 "gecme oranindan hesaplanir. Sansi ~%100 olan gorevler normalize "
                 "puanda ~0 katki yapar."),
    }
    return S.finalize_category("instruction_format", accuracy * 100,
                               WEIGHTS["instruction_format"], chance, metrics,
                               items=items, n=len(items))


# --- native eval capraz kontrol ---------------------------------------------


def native_eval_section(path: Path, categories: dict) -> dict | None:
    if path is None:
        return None
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001
        return {"path": str(path), "error": f"{type(error).__name__}: {error}"}
    native_bpb = data.get("bpb") or {}
    by_lang: dict[str, list[float]] = {}
    for key, value in native_bpb.items():
        lang = str(key).split("/")[0]
        if isinstance(value, (int, float)):
            by_lang.setdefault(lang, []).append(float(value))
    native_mean = {lang: round(sum(v) / len(v), 4) for lang, v in by_lang.items()}
    lm = categories.get("language_modeling") or {}
    v2_lang = {lang: detail.get("bpb") for lang, detail in
               (lm.get("metrics", {}).get("per_lang") or {}).items()}
    deltas = {lang: round(v2_lang[lang] - native_mean[lang], 4)
              for lang in native_mean if v2_lang.get(lang) is not None}
    native_order = _language_order(native_mean)
    v2_order = _language_order({k: v for k, v in v2_lang.items() if v is not None})
    grammar = data.get("grammar") or {}
    v2_grammar = (categories.get("grammar") or {}).get("metrics", {}).get("accuracy")
    return {
        "path": str(path),
        "checkpoint": data.get("checkpoint"),
        "step": data.get("step"),
        "native_bpb": native_mean,
        "v2_bpb": v2_lang,
        "delta_v2_minus_native": deltas,
        "native_language_order": native_order,
        "v2_language_order": v2_order,
        "language_order_consistent": (native_order is not None and v2_order is not None
                                      and native_order == v2_order),
        "native_grammar_accuracy": grammar.get("accuracy"),
        "v2_grammar_accuracy": v2_grammar,
        "note": ("Mutlak BPB karsilastirilamaz: farkli metinler, bf16 autocast (native) "
                 "ve fp32 vLLM cekirdekleri. Yalnizca dil sirasi (hangi dil daha iyi) ve "
                 "checkpoint'ler arasi trend tutarliligi yorumlanmali."),
    }


def _language_order(values: dict) -> list[str] | None:
    if len(values) < 2:
        return None
    return [lang for lang, _ in sorted(values.items(), key=lambda pair: pair[1])]


# --- kosu yonetimi -----------------------------------------------------------


def run_categories(runners: dict, names: list[str], fail_fast: bool = False,
                   on_progress=None) -> tuple[dict, list[dict]]:
    """Kategorileri sirayla kosar; hata olursa kaydedip devam eder."""
    categories: dict[str, dict] = {}
    errors: list[dict] = []
    for name in names:
        if name not in runners:
            raise SystemExit(f"bilinmeyen kategori: {name} (secenekler: {', '.join(runners)})")
        print(f"[bench] {name} ...", flush=True)
        try:
            category = runners[name]()
        except Exception as error:  # noqa: BLE001 - temiz toparlanma
            message = f"{type(error).__name__}: {error}"
            print(f"[bench] {name} HATA: {message}", flush=True)
            errors.append({"category": name, "error": message,
                           "traceback_tail": traceback.format_exc().splitlines()[-3:]})
            if on_progress is not None:
                on_progress(categories, errors)
            if fail_fast:
                break
            continue
        categories[name] = category
        print(f"[bench] {name}: {category['score']:.2f} puan "
              f"(sans {category['chance']}, n={category['n']})", flush=True)
        if on_progress is not None:
            on_progress(categories, errors)
    return categories, errors


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                         encoding="utf-8")
    temporary.replace(path)


def build_report(categories: dict, client: VLLMClient, args,
                 stability: dict | None = None,
                 throughput: dict | None = None,
                 server_metrics: dict | None = None,
                 errors: list[dict] | None = None,
                 native_eval: dict | None = None) -> dict:
    category_list = list(categories.values())
    total = S.total_scores(category_list)
    report = {
        "schema_version": S.SCHEMA_VERSION,
        "meta": {
            "model": args.model,
            "base_url": args.base_url,
            "vllm": client.version(),
            "served": client.models(),
            "checkpoint": args.checkpoint,
            "step": args.step,
            "vocab": str(args.vocab),
            "seed": args.seed,
            "decoding": "greedy (temperature=0), prompt_logprobs=1",
            "judge": "yok - tum puanlar kural tabanli ve deterministik",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "timing_seconds": args.timing,
            "repeat": args.repeat,
            "bootstrap": args.bootstrap,
            "schema_version": S.SCHEMA_VERSION,
        },
        "weights": WEIGHTS,
        "chance_levels": {name: category["chance"]
                          for name, category in categories.items()},
        "categories": categories,
        "total": total,
        "total_score": total["raw"],  # v1 ozet araclariyla uyum
        "repeat_stability": stability,
        "throughput": throughput,
        "vllm_metrics": server_metrics,
        "native_eval": native_eval,
        "errors": errors or [],
    }
    return report


def render_markdown(report: dict) -> str:
    meta = report["meta"]
    total = report["total"]
    lines = [
        "# Bozkurt vLLM benchmark v2 raporu",
        "",
        f"- Model: `{meta['model']}` (vLLM {meta.get('vllm', {}).get('version', '?')})",
        f"- Checkpoint: `{meta.get('checkpoint')}`"
        + (f" (adim {meta['step']})" if meta.get("step") is not None else ""),
        f"- Kodlama: {meta['decoding']}; yargic model: yok",
        f"- Tarih: {meta['generated_at']}; tekrar: {meta.get('repeat')}; "
        f"bootstrap: {meta.get('bootstrap')}",
        f"- **Ham toplam: {total['raw']} / 100**"
        + (f"  |  **Sans-normalize toplam: {total['normalized']}**"
           if total.get("normalized") is not None else "")
        + (f"  |  %95 GA (yaklasik): [{total['ci95'][0]}, {total['ci95'][1]}]"
           if total.get("ci95") else ""),
        "",
        "## Ozet",
        "",
        "| Kategori | n | Ham puan | Sans | Normalize | %95 GA | Agirlik |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for name, category in report["categories"].items():
        chance = "-" if category["chance"] is None else f"{category['chance']:.2f}"
        normalized = ("-" if category["normalized"] is None
                      else f"{category['normalized']:.3f}")
        ci = category["metrics"].get("ci95_score")
        ci_text = "-" if not ci else f"[{ci[0]:.1f}, {ci[1]:.1f}]"
        lines.append(f"| {name} | {category['n']} | {category['score']:.2f} | "
                     f"{chance} | {normalized} | {ci_text} | {category['weight']} |")
    lines.append("")
    if report.get("errors"):
        lines += ["## Hatalar", ""]
        for error in report["errors"]:
            lines.append(f"- `{error['category']}`: {error['error']}")
        lines.append("")
    if report.get("repeat_stability"):
        stability = report["repeat_stability"]
        lines += ["## Tekrar kosusu / gurultu tabani", "",
                  f"Ayni ayarlarla {stability['runs']} kosu; gurultu tabani "
                  f"(en buyuk kategori farki): **{stability['noise_floor']}** puan.", ""]
        lines += ["| Kategori | Puanlar | Fark |", "|---|---|---:|"]
        for name, detail in stability["per_category"].items():
            scores = ", ".join(f"{v:.2f}" for v in detail["scores"])
            spread = "-" if detail["spread"] is None else f"{detail['spread']:.2f}"
            lines.append(f"| {name} | {scores} | {spread} |")
        lines.append("")
    if report.get("throughput"):
        throughput = report["throughput"]
        lines += ["## Throughput", "",
                  f"- Istek: {throughput.get('requests')} "
                  f"(yeniden deneme: {throughput.get('retries')})",
                  f"- Istem token: {throughput.get('prompt_tokens')}, uretim token: "
                  f"{throughput.get('completion_tokens')}, sure: "
                  f"{throughput.get('request_seconds')} s",
                  f"- Istemci tarafi: {throughput.get('prompt_tokens_per_s')} istem tok/s, "
                  f"{throughput.get('completion_tokens_per_s')} uretim tok/s; "
                  f"p50 {throughput.get('latency_p50_s')} s, p95 {throughput.get('latency_p95_s')} s"]
        server = report.get("vllm_metrics") or {}
        if server.get("metrics_available"):
            lines.append(f"- Sunucu (/metrics): {server.get('prompt_tokens_per_s')} istem "
                         f"tok/s, {server.get('generation_tokens_per_s')} uretim tok/s")
        lines.append("")
    if report.get("native_eval"):
        native = report["native_eval"]
        lines += ["## Native eval capraz kontrolu", ""]
        if native.get("error"):
            lines.append(f"- Okunamadi: {native['error']}")
        else:
            lines += [
                f"- Kaynak: `{native['path']}` (adim {native.get('step')})",
                f"- BPB native: {native['native_bpb']}",
                f"- BPB v2: {native['v2_bpb']}",
                f"- Fark (v2 - native): {native['delta_v2_minus_native']}",
                f"- Dil sirasi tutarli: **{native['language_order_consistent']}** "
                f"(native {native['native_language_order']}, v2 {native['v2_language_order']})",
                f"- Gramer: native {native.get('native_grammar_accuracy')} / "
                f"v2 {native.get('v2_grammar_accuracy')} (farkli cift setleri)",
            ]
            lines.append(f"- Not: {native['note']}")
        lines.append("")
    lines += ["## Kategori ayrintilari", ""]
    for name, category in report["categories"].items():
        lines.append(f"### {name} - {category['score']:.2f} puan "
                     f"(sans {category['chance']}, n={category['n']})")
        lines.append("")
        for key, value in category["metrics"].items():
            if isinstance(value, dict):
                lines.append(f"- {key}: " + ", ".join(f"{k}={v}" for k, v in value.items()))
            elif isinstance(value, list) and len(value) > 8:
                lines.append(f"- {key}: [{value[0]}, ..., {value[-1]}]")
            else:
                lines.append(f"- {key}: {value}")
        if name == "grammar":
            items = sorted(category["items"], key=lambda item: item["margin"])
            lines.append("- Modelin yanildigi 3 cift (en dusuk marj):")
            for item in items[:3]:
                lines.append(f"  - marj {item['margin']:+.4f}: dogru `{item['good']}` / "
                             f"bozuk `{item['bad']}`")
            lines.append("- Modelin dogru ayirdigi 3 cift (en yuksek marj):")
            for item in items[-3:]:
                lines.append(f"  - marj {item['margin']:+.4f}: dogru `{item['good']}` / "
                             f"bozuk `{item['bad']}`")
        elif name == "generation":
            for item in category["items"]:
                lines.append(f"- [{item['lang']}] `{item['prompt']}` -> "
                             f"`{item['generated'][:160]}` (puan {item['prompt_score']}, "
                             f"r4 {item['repeat4']}, d2 {item['distinct2']}, "
                             f"h {item['entropy_norm']})")
        elif name == "instruction_format":
            for item in category["items"]:
                mark = "OK" if item["ok"] else "X"
                lines.append(f"- [{mark}] {item['desc']}: `{item['generated'][:80]}` "
                             f"(sans {item['chance']:.4f})")
        elif name == "context":
            for item in category["items"]:
                mark = "OK" if item["correct"] else "X"
                lines.append(f"- [{mark}] len {item['length']} {item['mode']} "
                             f"konum {item['position']} hedef {item['target_city']} "
                             f"({item['target_code']}): tahmin {item['predicted']}, "
                             f"marj {item['margin']:+.4f}")
        lines.append("")
    lines += [
        "## Sinirlamalar",
        "",
        "- Kucuk model: bilgi/matematik/mantik problarinda sansa yakin sonuclar",
        "  beklenir; guven araliklari bunu acikca gosterir.",
        "- Bootstrap GA'lar yuzdelik yontemdir ve madde bagimsizligi varsayar;",
        "  toplam GA kategori araliklarindan yaklasik olarak yayilir.",
        "- Uretim metrikleri dejenerasyonu olcer, akiciligi degil; rastgele token",
        "  dizisi de yuksek distinct/entropi alir.",
        "- Sans normalizasyonu dogrusal bir olcektir; tavan (100) keyfidir ve",
        "  kategoriler arasi karsilastirmada dikkatli okunmalidir.",
        "- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token fark",
        "  vardir; marji bu tabanin altinda kalan maddeler 'near_tie' isaretlenir.",
        "- Tek GPU, tek sunucu, referans model karsilastirmasi yok: mutlak",
        "  puanlardan cok ayni sistemle yapilan karsilastirmalar anlamlidir.",
        "",
    ]
    return "\n".join(lines)


# --- ana dongu ---------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="bozkurt-50m")
    parser.add_argument("--vocab", type=Path,
                        default=ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path,
                        default=ROOT / "runs" / "bench_vllm_v2" / "bench-50m")
    parser.add_argument("--only", nargs="*", default=None,
                        help="yalnizca bu kategorileri kos (orn. grammar code)")
    parser.add_argument("--repeat", type=int, default=2,
                        help="ayni ayarlarla kosu sayisi (>=2 ise gurultu tabani)")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--retry-backoff", type=float, default=2.0)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--context-lengths", type=int, nargs="*",
                        default=T.CONTEXT_LENGTHS)
    parser.add_argument("--native-eval", type=Path, default=None,
                        help="scripts/colab_train/eval_model.py JSON ciktisi")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--tag", default=None, help="cikti dosyasi oneki")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat >= 1 olmali")
    if not args.context_lengths or any(length <= 0 for length in args.context_lengths):
        parser.error("--context-lengths pozitif tam sayilar olmali")
    if args.step is None and args.checkpoint:
        args.step = step_from_text(args.checkpoint)
    return args


def step_from_text(text: str) -> int | None:
    """'...step061035.pt' / 'mid-step001500' gibi adlardan adim numarasi."""
    match = re.search(r"step[_-]?0*(\d+)", str(text), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.timing = 0.0
    from bozkurt.dataset import Vocab  # yalnizca CPU; GPU'ya dokunmaz

    started = time.time()
    vocab = Vocab.load(args.vocab)
    client = VLLMClient(args.base_url, args.model, timeout=args.timeout,
                        max_retries=args.max_retries,
                        retry_backoff=args.retry_backoff)
    # Sunucunun cevap verdigini erken dogrula (gecici hatada istemci yeniden dener).
    try:
        client.ping()
    except Exception as error:  # noqa: BLE001 - anlasilir mesajla cik
        print(f"[bench] Sunucuya ulasilamadi: {args.base_url}: "
              f"{type(error).__name__}: {error}", file=sys.stderr)
        print("[bench] vLLM ayakta mi? (serve.sh / --base-url)", file=sys.stderr)
        return 2
    metrics_before = client.server_metrics()
    metrics_started = time.perf_counter()

    def runners() -> dict:
        return {
            "language_modeling": lambda: category_language_modeling(
                client, vocab, args.bootstrap, args.seed),
            "grammar": lambda: category_grammar(client, vocab, args.bootstrap, args.seed),
            "knowledge": lambda: category_mc(client, vocab, "knowledge", T.KNOWLEDGE,
                                              WEIGHTS["knowledge"], args.bootstrap, args.seed),
            "math": lambda: category_mc(client, vocab, "math", T.MATH,
                                        WEIGHTS["math"], args.bootstrap, args.seed),
            "logic": lambda: category_mc(client, vocab, "logic", T.LOGIC,
                                         WEIGHTS["logic"], args.bootstrap, args.seed),
            "code": lambda: category_code(client, vocab, args.bootstrap, args.seed),
            "generation": lambda: category_generation(client, vocab, args.bootstrap,
                                                      args.seed),
            "context": lambda: category_context(client, vocab, args.bootstrap, args.seed,
                                                args.context_lengths, args.max_model_len),
            "instruction_format": lambda: category_instruction(
                client, vocab, args.bootstrap, args.seed),
        }

    selected = args.only or list(runners())
    args.out.mkdir(parents=True, exist_ok=True)
    runs: list[dict] = []
    errors: list[dict] = []
    main_categories: dict = {}
    for repeat_index in range(args.repeat):
        print(f"[bench] ---- kosu {repeat_index + 1}/{args.repeat} ----", flush=True)

        def save_partial(categories_so_far: dict, errors_so_far: list[dict],
                         _repeat_index: int = repeat_index) -> None:
            # Uzun kosuda kesilme olursa o ana kadarki sonuclar kaybolmasin.
            if _repeat_index != 0:
                return
            _write_json(args.out / "partial.json", {
                "schema_version": S.SCHEMA_VERSION,
                "meta": {"model": args.model, "checkpoint": args.checkpoint,
                         "step": args.step, "partial": True,
                         "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                "categories": categories_so_far,
                "errors": [*errors, *errors_so_far],
            })

        categories, run_errors = run_categories(runners(), selected,
                                                fail_fast=args.fail_fast,
                                                on_progress=save_partial)
        runs.append({name: category["score"] for name, category in categories.items()})
        if repeat_index == 0:
            main_categories = categories
        errors.extend(run_errors)
        if run_errors and args.fail_fast:
            break

    stability = S.diff_stability(runs, list(selected)) if len(runs) >= 2 else None
    elapsed_metrics = time.perf_counter() - metrics_started
    metrics_after = client.server_metrics()
    throughput = client.throughput()
    server = server_throughput(metrics_before, metrics_after, elapsed_metrics)

    args.timing = round(time.time() - started, 1)
    native = native_eval_section(args.native_eval, main_categories)
    report = build_report(main_categories, client, args, stability=stability,
                          throughput=throughput, server_metrics=server,
                          errors=errors, native_eval=native)
    schema_errors = S.validate_report(report)
    if schema_errors:
        report["meta"]["schema_errors"] = schema_errors
        print(f"[bench] UYARI: sema hatalari: {schema_errors}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or "bench"
    json_path = args.out / f"{tag}.json"
    md_path = args.out / f"{tag}.md"
    _write_json(json_path, report)
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"[bench] ham toplam: {report['total']['raw']} / 100 "
          f"(normalize: {report['total']['normalized']})", flush=True)
    print(f"[bench] yazildi: {json_path} ve {md_path}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
