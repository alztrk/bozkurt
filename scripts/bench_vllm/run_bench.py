"""Bozkurt icin vLLM tabanli, deterministik ve kural-tabanli benchmark.

Kullanim (WSL, vLLM sunucusu ayaktayken):
    python scripts/bench_vllm/run_bench.py \
        --base-url http://localhost:8000 --model bozkurt-50m \
        --out runs/bench_vllm/bench-50m

Puanlama: her kategori 0-100 arasi, agirlikli toplam. Tum gorevler
deterministiktir (greedy, temperature=0) ve LLM yargici kullanmaz; her
kategori icin sans seviyesi (chance level) raporlanir.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import bench_tasks as T  # noqa: E402
from bozkurt.dataset import Vocab  # noqa: E402

BOS_ID, EOS_ID, PAD_ID = 256, 257, 258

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

# BPB -> 0-100 eslemesi: 8 bit/bayt = tekdüze bayt tabani (0 puan),
# 1.5 bit/bayt = GPT-2 sinifi Ingilizce (100 puan).
BPB_FLOOR, BPB_CEIL = 8.0, 1.5


def bpb_score(bpb: float) -> float:
    return max(0.0, min(100.0, 100.0 * (BPB_FLOOR - bpb) / (BPB_FLOOR - BPB_CEIL)))


def decode_tokens(vocab: Vocab, ids: list[int]) -> str:
    data = vocab.decode_bytes([i for i in ids if i not in (EOS_ID, PAD_ID)])
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        if "unexpected end of data" in error.reason and error.start >= len(data) - 3:
            return data[: error.start].decode("utf-8")
        return data.decode("utf-8", errors="replace")


class Client:
    """vLLM OpenAI-uyumlu /v1/completions istemcisi (token-id tabanli)."""

    def __init__(self, base_url: str, model: str, timeout: float = 600.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(self.base_url + path, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict) -> dict:
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {error.code}: {body[:2000]}") from error

    def completions(
        self,
        prompts: list[list[int]],
        *,
        max_tokens: int = 1,
        prompt_logprobs: int | None = None,
        logprobs: int | None = None,
        temperature: float = 0.0,
        stop_token_ids: tuple[int, ...] = (EOS_ID, PAD_ID),
        seed: int = 0,
    ) -> list[dict]:
        payload = {
            "model": self.model,
            "prompt": prompts,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stop_token_ids": list(stop_token_ids),
            "return_token_ids": True,
            "seed": seed,
        }
        if prompt_logprobs is not None:
            payload["prompt_logprobs"] = prompt_logprobs
        if logprobs is not None:
            payload["logprobs"] = logprobs
        data = self._post("/v1/completions", payload)
        if "error" in data:
            raise RuntimeError(data["error"])
        return sorted(data["choices"], key=lambda choice: choice["index"])

    def score(self, prompts: list[list[int]], starts: list[int] | None = None) -> list[dict]:
        """Her istem icin [start, son) araliginin toplam NLL'i ve token sayisi."""
        choices = self.completions(prompts, max_tokens=1, prompt_logprobs=1)
        starts = starts or [1] * len(prompts)
        results = []
        for ids, start, choice in zip(prompts, starts, choices):
            prompt_logprobs = choice["prompt_logprobs"] or [None] * len(ids)
            total, counted, missing = 0.0, 0, 0
            for position in range(max(start, 1), len(ids)):
                entry = prompt_logprobs[position]
                token_entry = entry.get(str(ids[position])) if entry else None
                if token_entry is None:
                    missing += 1
                    continue
                total -= float(token_entry["logprob"])
                counted += 1
            results.append({"nll": total, "tokens": counted, "missing": missing})
        return results

    def generate(self, prompts: list[list[int]], max_tokens: int) -> list[list[int]]:
        choices = self.completions(prompts, max_tokens=max_tokens)
        generated = []
        for choice in choices:
            ids = list(choice.get("token_ids") or [])
            for index, token in enumerate(ids):
                if token in (EOS_ID, PAD_ID):
                    ids = ids[:index]
                    break
            generated.append(ids)
        return generated


# --- yardimcilar -----------------------------------------------------------

def ids_with_bos(vocab: Vocab, text: str) -> list[int]:
    return [BOS_ID, *vocab.encode(text)]


def mc_question(client: Client, vocab: Vocab, item: dict) -> dict:
    prefix = ids_with_bos(vocab, item["question"] + "\n")
    prompts = [prefix + vocab.encode(choice) for choice in item["choices"]]
    scored = client.score(prompts, starts=[len(prefix)] * len(prompts))
    means = [s["nll"] / max(s["tokens"], 1) for s in scored]
    best = min(range(len(means)), key=means.__getitem__)
    return {
        "id": item["id"],
        "correct": best == item["answer"],
        "predicted": best,
        "answer": item["answer"],
        "mean_nll": [round(m, 4) for m in means],
        "missing": sum(s["missing"] for s in scored),
    }


def summarize_mc(name: str, items: list[dict], weight: int, chance: float,
                 extra: dict | None = None) -> dict:
    correct = sum(1 for item in items if item["correct"])
    accuracy = correct / len(items)
    return {
        "name": name,
        "score": round(accuracy * 100, 2),
        "weight": weight,
        "chance": round(chance * 100, 2),
        "metrics": {"accuracy": round(accuracy, 4), "correct": correct, "total": len(items),
                    **(extra or {})},
        "items": items,
    }


# --- kategoriler -----------------------------------------------------------

def category_language_modeling(client: Client, vocab: Vocab) -> dict:
    details = {}
    bpb_all = []
    for lang, texts in T.BPB_TEXTS.items():
        nats, nbytes = 0.0, 0
        per_text = []
        for text in texts:
            ids = ids_with_bos(vocab, text)
            result = client.score([ids], starts=[1])[0]
            byte_count = len(text.encode("utf-8"))
            nats += result["nll"]
            nbytes += byte_count
            per_text.append({
                "tokens": len(ids) - 1,
                "bytes": byte_count,
                "bpb": round(result["nll"] / math.log(2) / byte_count, 4),
            })
        bpb = nats / math.log(2) / nbytes
        bpb_all.append(bpb)
        details[lang] = {
            "bpb": round(bpb, 4),
            "perplexity_per_token": round(math.exp(nats / sum(t["tokens"] for t in per_text)), 3),
            "tokens": sum(t["tokens"] for t in per_text),
            "bytes": nbytes,
            "per_text": per_text,
        }
    mean_bpb = sum(bpb_all) / len(bpb_all)
    return {
        "name": "language_modeling",
        "score": round(bpb_score(mean_bpb), 2),
        "weight": WEIGHTS["language_modeling"],
        "chance": 0.0,  # tekduze bayt modeli 8 bit/bayt = 0 puan
        "metrics": {"mean_bpb": round(mean_bpb, 4),
                    "bpb_mapping": f"100 puan: <= {BPB_CEIL} bpb, 0 puan: >= {BPB_FLOOR} bpb"},
        "details": details,
    }


def category_grammar(client: Client, vocab: Vocab) -> dict:
    from ref_benchmark import GRAMMAR_PAIRS

    pairs = list(dict.fromkeys(GRAMMAR_PAIRS))
    prompts, meta = [], []
    for good, bad in pairs:
        prompts.append(ids_with_bos(vocab, good))
        prompts.append(ids_with_bos(vocab, bad))
        meta.append((good, bad))
    scored = []
    for start in range(0, len(prompts), 32):
        chunk = prompts[start:start + 32]
        results = client.score(chunk, starts=[1] * len(chunk))
        for ids, result in zip(chunk, results):
            scored.append({
                "nll": result["nll"] / max(len(ids) - 1, 1),  # token basina
                "tokens": len(ids) - 1,
            })
    details, correct, margins = [], 0, []
    for index, (good, bad) in enumerate(meta):
        good_nll, bad_nll = scored[2 * index]["nll"], scored[2 * index + 1]["nll"]
        margin = bad_nll - good_nll  # pozitif: dogru cumle daha dusuk NLL
        ok = margin > 0
        correct += ok
        margins.append(margin)
        details.append({"good": good, "bad": bad, "margin": round(margin, 4), "ok": ok})
    accuracy = correct / len(meta)
    margins_sorted = sorted(margins)
    return {
        "name": "grammar",
        "score": round(accuracy * 100, 2),
        "weight": WEIGHTS["grammar"],
        "chance": 50.0,
        "metrics": {
            "accuracy": round(accuracy, 4),
            "correct": correct,
            "total": len(meta),
            "mean_margin": round(sum(margins) / len(margins), 4),
            "median_margin": round(margins_sorted[len(margins) // 2], 4),
            "ties_abs_lt_0.01": sum(1 for m in margins if abs(m) < 0.01),
        },
        "items": details,
    }


def category_mc(client, vocab, name, items, weight) -> dict:
    results = [mc_question(client, vocab, item) for item in items]
    return summarize_mc(name, results, weight, chance=0.25)


def category_code(client: Client, vocab: Vocab) -> dict:
    mc_items = []
    for index, item in enumerate(T.CODE):
        choices = [item["expected"], *item["distractors"]]
        position = index % len(choices)
        correct = choices.pop(0)
        choices.insert(position, correct)
        mc_items.append({"id": item["id"], "question": item["prompt"],
                         "choices": choices, "answer": position})
    mc = category_mc(client, vocab, "code", mc_items, WEIGHTS["code"])
    # Ek deterministik metrik: greedy ilk token beklenen ilk tokenla ayni mi?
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
            "id": item["id"],
            "expected_token": expected_first,
            "got_token": got,
            "expected_text": decode_tokens(vocab, [expected_first]),
            "got_text": decode_tokens(vocab, [got]) if got is not None else "",
            "ok": ok,
        })
    mc["metrics"]["top1_first_token"] = round(top1 / len(T.CODE), 4)
    # Sans: sozlukte tek token secimi ~1/16384; MC sansi %25.
    mc["metrics"]["top1_chance"] = round(1 / 16384, 6)
    mc["code_top1"] = details
    return mc


def generation_metrics(token_ids: list[int]) -> dict:
    if not token_ids:
        return {"distinct1": 0.0, "distinct2": 0.0, "repeat4": 0.0}
    distinct1 = len(set(token_ids)) / len(token_ids)
    bigrams = [tuple(token_ids[i:i + 2]) for i in range(len(token_ids) - 1)]
    distinct2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    grams = [tuple(token_ids[i:i + 4]) for i in range(len(token_ids) - 3)]
    repeat4 = 1.0 - len(set(grams)) / len(grams) if grams else 0.0
    return {"distinct1": round(distinct1, 4), "distinct2": round(distinct2, 4),
            "repeat4": round(repeat4, 4)}


def category_generation(client: Client, vocab: Vocab) -> dict:
    results = []
    for item in T.GENERATION_PROMPTS:
        ids = ids_with_bos(vocab, item["prompt"])
        generated = client.generate([ids], max_tokens=32)[0]
        metrics = generation_metrics(generated)
        results.append({
            "lang": item["lang"],
            "prompt": item["prompt"],
            "generated": decode_tokens(vocab, generated),
            "tokens": len(generated),
            **metrics,
        })
    per_prompt = [0.5 * (1.0 - r["repeat4"]) + 0.5 * r["distinct2"] for r in results]
    score = 100.0 * sum(per_prompt) / len(per_prompt)
    return {
        "name": "generation",
        "score": round(score, 2),
        "weight": WEIGHTS["generation"],
        # Rastgele token dizisi de distinct=1, repeat4=0 alir: bu metrik
        # akiciligi degil dejenerasyonu (tekrara dusmeyi) olcer.
        "chance": None,
        "metrics": {
            "mean_distinct1": round(sum(r["distinct1"] for r in results) / len(results), 4),
            "mean_distinct2": round(sum(r["distinct2"] for r in results) / len(results), 4),
            "mean_repeat4": round(sum(r["repeat4"] for r in results) / len(results), 4),
            "note": "Metrik dejenerasyonu olcer; rastgele metin de yuksek distinct alir.",
        },
        "items": results,
    }


def build_context_ids(vocab: Vocab, target_tokens: int, position: str,
                      needle: str) -> list[int]:
    filler = vocab.encode(T.CONTEXT_FILLER)
    needle_ids = vocab.encode(needle)
    length = max(target_tokens - len(needle_ids), 8)
    repeated = [filler[i % len(filler)] for i in range(length)]
    if position == "bas":
        offset = 4
    elif position == "orta":
        offset = (length - 1) // 2
    elif position == "son":
        offset = length - 2
    else:
        raise ValueError(position)
    return repeated[:offset] + needle_ids + repeated[offset:]


def category_context(client: Client, vocab: Vocab) -> dict:
    details = []
    per_length = {}
    combo = 0
    for length_name, length in T.CONTEXT_LENGTHS.items():
        correct = 0
        for position in T.CONTEXT_POSITIONS:
            # Igne her kombinasyonda farkli bir kod/sehirden secilir:
            # "hep ilk secenek dogru" yanliligi puan uretemez.
            needle_index = combo % len(T.CONTEXT_CODES)
            combo += 1
            code = T.CONTEXT_CODES[needle_index]
            city = T.CONTEXT_CITIES[needle_index]
            needle = T.CONTEXT_NEEDLE.format(code=code, city=city)
            context_ids = build_context_ids(vocab, length, position, needle)
            prefix = [BOS_ID] + context_ids + vocab.encode("\n" + T.CONTEXT_QUESTION + "\n")
            prompts = [prefix + vocab.encode(choice) for choice in T.CONTEXT_CODES]
            scored = client.score(prompts, starts=[len(prefix)] * len(prompts))
            means = [s["nll"] / max(s["tokens"], 1) for s in scored]
            best = min(range(len(means)), key=means.__getitem__)
            ok = best == needle_index
            correct += ok
            details.append({
                "length": length_name, "context_tokens": len(context_ids),
                "position": position, "correct": ok, "predicted": best,
                "answer": needle_index,
                "mean_nll": [round(m, 4) for m in means],
                "missing": sum(s["missing"] for s in scored),
            })
        per_length[length_name] = correct / len(T.CONTEXT_POSITIONS)
    accuracy = sum(per_length.values()) / len(per_length)
    return {
        "name": "context",
        "score": round(accuracy * 100, 2),
        "weight": WEIGHTS["context"],
        "chance": 25.0,
        "metrics": {
            "accuracy": round(accuracy, 4),
            "accuracy_short": round(per_length["short"], 4),
            "accuracy_long": round(per_length["long"], 4),
            "needles": [T.CONTEXT_NEEDLE.format(code=c, city=s)
                        for c, s in zip(T.CONTEXT_CODES, T.CONTEXT_CITIES)],
        },
        "items": details,
    }


def chance_for_check(vocab: Vocab, pattern: str) -> float:
    """Rastgele tek tokenin bicim kontrolunu gecme olasiligi (sozluk uzerinden)."""
    regex = re.compile(pattern)
    hits = 0
    for token in range(260, vocab.total_size):
        text = decode_tokens(vocab, [token])
        if regex.search(text):
            hits += 1
    return hits / (vocab.total_size - 260)


def category_instruction(client: Client, vocab: Vocab) -> dict:
    results = []
    for item in T.INSTRUCTION:
        ids = ids_with_bos(vocab, item["prompt"])
        generated = client.generate([ids], max_tokens=8)[0]
        text = decode_tokens(vocab, generated)
        ok = bool(re.search(item["check"], text))
        results.append({
            "id": item["id"], "desc": item["desc"], "prompt": item["prompt"],
            "generated": text, "check": item["check"], "ok": ok,
            "chance": round(chance_for_check(vocab, item["check"]), 4),
        })
    passed = sum(1 for r in results if r["ok"])
    chance = sum(r["chance"] for r in results) / len(results)
    return {
        "name": "instruction_format",
        "score": round(100.0 * passed / len(results), 2),
        "weight": WEIGHTS["instruction_format"],
        "chance": round(chance * 100, 4),
        "metrics": {
            "passed": passed, "total": len(results),
            "note": "Base model: yumusak degerlendirme; kontrol regex'leri heuristiktir.",
        },
        "items": results,
    }


# --- rapor -----------------------------------------------------------------

def build_report(categories: list[dict], client: Client, args) -> dict:
    try:
        version = client._get("/version")
    except Exception:
        version = {}
    try:
        models = client._get("/v1/models")["data"]
    except Exception:
        models = []
    total = sum(c["score"] * c["weight"] for c in categories) / sum(
        c["weight"] for c in categories)
    return {
        "meta": {
            "model": args.model,
            "base_url": args.base_url,
            "vllm": version,
            "served": models,
            "checkpoint": args.checkpoint,
            "vocab": str(args.vocab),
            "seed": args.seed,
            "decoding": "greedy (temperature=0), prompt_logprobs=1",
            "judge": "yok - tum puanlar kural tabanli ve deterministik",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "timing_seconds": args.timing,
        },
        "weights": WEIGHTS,
        "categories": {c["name"]: c for c in categories},
        "total_score": round(total, 2),
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Bozkurt - vLLM benchmark raporu",
        "",
        f"- Model: `{report['meta']['model']}` (vLLM {report['meta']['vllm'].get('version', '?')})",
        f"- Checkpoint: `{report['meta']['checkpoint']}`",
        f"- Kodlama: {report['meta']['decoding']}; yargic model: yok",
        f"- Tarih: {report['meta']['generated_at']}",
        f"- **Toplam agirlikli puan: {report['total_score']} / 100**",
        "",
        "## Ozet",
        "",
        "| Kategori | Puan | Sans | Agirlik | Agirlikli |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, cat in report["categories"].items():
        chance = "-" if cat.get("chance") is None else f"{cat['chance']:.2f}"
        lines.append(
            f"| {name} | {cat['score']:.2f} | {chance} | {cat['weight']} | "
            f"{cat['score'] * cat['weight'] / 100:.2f} |"
        )
    lines += ["", "## Kategori ayrintilari", ""]
    for name, cat in report["categories"].items():
        lines.append(f"### {name} - {cat['score']:.2f} puan")
        lines.append("")
        metrics = {k: v for k, v in cat.get("metrics", {}).items()}
        for key, value in metrics.items():
            lines.append(f"- {key}: {value}")
        if name == "language_modeling":
            for lang, detail in cat["details"].items():
                lines.append(f"- {lang}: bpb {detail['bpb']} "
                             f"(ppl/token {detail['perplexity_per_token']}, "
                             f"{detail['tokens']} token, {detail['bytes']} bayt)")
        if name == "grammar":
            items = sorted(cat["items"], key=lambda item: item["margin"])
            lines.append("- Modelin yanildigi 3 cift (en dusuk marj):")
            for item in items[:3]:
                lines.append(f"  - marj {item['margin']:+.3f}: dogru `{item['good']}` / "
                             f"bozuk `{item['bad']}`")
            lines.append("- Modelin dogru ayirdigi 3 cift (en yuksek marj):")
            for item in items[-3:]:
                lines.append(f"  - marj {item['margin']:+.3f}: dogru `{item['good']}` / "
                             f"bozuk `{item['bad']}`")
        if name == "generation":
            for item in cat["items"]:
                lines.append(f"- [{item['lang']}] `{item['prompt']}` -> "
                             f"`{item['generated'][:160]}` "
                             f"(d1 {item['distinct1']}, d2 {item['distinct2']}, "
                             f"r4 {item['repeat4']})")
        if name == "instruction_format":
            for item in cat["items"]:
                mark = "OK" if item["ok"] else "X"
                lines.append(f"- [{mark}] {item['desc']}: `{item['generated'][:80]}` "
                             f"(sans {item['chance']:.4f})")
        lines.append("")
    lines += [
        "## Sinirlamalar",
        "",
        "- Kucuk modellerde bilgi, matematik ve mantik problarinda sansa yakin",
        "  sonuclar beklenir; tablo bunu oldugu gibi yansitir.",
        "- Uretim kalitesi metrikleri (distinct-n, repeat-4) dejenerasyonu olcer,",
        "  akiciligi degil; rastgele metin de yuksek distinct alir.",
        "- Yargic LLM kullanilmadi: 50M base modelin uretimi gurultulu, yargic karari",
        "  deterministik degil ve kosular arasi degisir. Tum puanlar kural tabanlidir.",
        "- vLLM cekirdekleri ile referans PyTorch arasinda ~1e-3 nat/token duzeyinde",
        "  sayisal fark vardir (fp32 agirliklarda bile); marji kucuk ciftler etkilenebilir.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", default="bozkurt-50m")
    parser.add_argument("--vocab", type=Path,
                        default=ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab")
    parser.add_argument("--checkpoint", default=(
        "C:/Users/agnes/AppData/Local/Temp/opencode/remote_ckpt/"
        "mirror/50m_pretrain-step061035.pt"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "bench_vllm" / "bench-50m")
    parser.add_argument("--only", nargs="*", default=None,
                        help="yalnizca bu kategorileri kos (orn. grammar code)")
    args = parser.parse_args()

    started = time.time()
    problems = T.validate()
    if problems:
        raise SystemExit("gorev seti sorunlari:\n- " + "\n- ".join(problems))
    vocab = Vocab.load(args.vocab)
    client = Client(args.base_url, args.model)
    # Sunucunun cevap verdigini erken dogrula.
    client._get("/v1/models")

    runners = {
        "language_modeling": lambda: category_language_modeling(client, vocab),
        "grammar": lambda: category_grammar(client, vocab),
        "knowledge": lambda: category_mc(client, vocab, "knowledge", T.KNOWLEDGE,
                                         WEIGHTS["knowledge"]),
        "math": lambda: category_mc(client, vocab, "math", T.MATH, WEIGHTS["math"]),
        "logic": lambda: category_mc(client, vocab, "logic", T.LOGIC, WEIGHTS["logic"]),
        "code": lambda: category_code(client, vocab),
        "generation": lambda: category_generation(client, vocab),
        "context": lambda: category_context(client, vocab),
        "instruction_format": lambda: category_instruction(client, vocab),
    }
    selected = args.only or list(runners)
    categories = []
    for name in selected:
        if name not in runners:
            raise SystemExit(f"bilinmeyen kategori: {name} (secenekler: {', '.join(runners)})")
        print(f"[bench] {name} ...", flush=True)
        category = runners[name]()
        categories.append(category)
        print(f"[bench] {name}: {category['score']:.2f} puan", flush=True)

    args.timing = round(time.time() - started, 1)
    report = build_report(categories, client, args)
    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "bench-50m.json"
    md_path = args.out / "bench-50m.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"[bench] toplam: {report['total_score']} / 100", flush=True)
    print(f"[bench] yazildi: {json_path} ve {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
