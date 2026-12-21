"""v2 puanlama cekirdegi: sans normalizasyonu, bootstrap guven araliklari ve
deterministik metrikler.

Tasarim ilkeleri:
- Tum fonksiyonlar saf Python'dur (numpy/torch gerekmez) ve tohumludur; ayni
  girdi + ayni tohum her zaman ayni ciktiyi verir.
- Bootstrap yuzdelik yontemi kullanilir (percentile bootstrap). Kucuk orneklem
  icin yanlilik bilinir; bu yuzden MC dogruluklarinda Wilson araligi da
  raporlanir.
- Sans normalizasyonu: ``(puan - sans) / (100 - sans)``, [0, 1] araligina
  kirpilir. Sans None ise (uretim kalitesi) normalizasyon yoktur.
"""

from __future__ import annotations

import math
import random
import re
import zlib
from collections import Counter

SCHEMA_VERSION = "bench_vllm_v2.1"

# --- temel -----------------------------------------------------------------


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def bpb_score(bpb: float, floor: float = 8.0, ceil: float = 1.5) -> float:
    """BPB -> 0-100. 8 bit/bayt tekduze bayt tabani (0), 1.5 GPT-2 sinifi (100)."""
    return clamp(100.0 * (floor - bpb) / (floor - ceil), 0.0, 100.0)


def normalize_score(score: float, chance: float | None) -> float | None:
    """Sans duzeltmeli normalize puan; 0 = sans, 1 = tavan."""
    if chance is None:
        return None
    span = 100.0 - chance
    if span <= 0:
        return None
    return round(clamp((score - chance) / span, 0.0, 1.0), 4)


# --- guven araliklari --------------------------------------------------------


def bootstrap_mean_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05,
                      seed: int = 0) -> list[float] | None:
    """Ortalamanin yuzdelik bootstrap GA'si (ayni birimde dondurur)."""
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    stats = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        stats.append(total / n)
    stats.sort()
    lo = stats[int(alpha / 2 * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return [round(lo, 6), round(hi, 6)]


def bootstrap_ratio_ci(numerators: list[float], denominators: list[float],
                       n_boot: int = 2000, alpha: float = 0.05,
                       seed: int = 0) -> list[float] | None:
    """Oran (orn. toplam bit / toplam bayt) icin belge bazli bootstrap GA."""
    if not numerators or len(numerators) != len(denominators):
        return None
    rng = random.Random(seed)
    n = len(numerators)
    stats = []
    for _ in range(n_boot):
        num, den = 0.0, 0.0
        for _ in range(n):
            index = rng.randrange(n)
            num += numerators[index]
            den += denominators[index]
        if den > 0:
            stats.append(num / den)
    if not stats:
        return None
    stats.sort()
    lo = stats[int(alpha / 2 * len(stats))]
    hi = stats[min(len(stats) - 1, int((1 - alpha / 2) * len(stats)))]
    return [round(lo, 6), round(hi, 6)]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """Oran icin Wilson skor araligi (kucuk n'de bootstrap'a tamamlayici)."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# --- uretim metrikleri -------------------------------------------------------


def token_entropy(token_ids: list[int]) -> float:
    """Uretilen token dizisinin Shannon entropisi (bit)."""
    if not token_ids:
        return 0.0
    counts = Counter(token_ids)
    n = len(token_ids)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def normalized_entropy(token_ids: list[int]) -> float:
    """Entropi / log2(n); n token icin ulasilabilir ust sinir 1.0."""
    if len(token_ids) < 2:
        return 0.0
    return token_entropy(token_ids) / math.log2(len(token_ids))


def distinct_n(token_ids: list[int], n: int) -> float:
    if len(token_ids) < n:
        return 1.0 if token_ids else 0.0
    grams = [tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1)]
    return len(set(grams)) / len(grams)


def repeat_n(token_ids: list[int], n: int = 4) -> float:
    """1 - benzersiz n-gram orani (v1'deki repeat4)."""
    if len(token_ids) < n:
        return 0.0
    grams = [tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def max_ngram_count(token_ids: list[int], n: int = 4) -> int:
    if len(token_ids) < n:
        return 0
    grams = [tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1)]
    return max(Counter(grams).values(), default=0)


def compression_ratio(text: str) -> float:
    """zlib sikistirma orani (kucuk = daha cok tekrar/duzenlilik)."""
    data = text.encode("utf-8")
    if not data:
        return 0.0
    return len(zlib.compress(data, 9)) / len(data)


_WORD_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüâîû]+")
_FRONT = set("eiöü")
_BACK = set("aıou")
# Iki-yonlu uyum gerektiren (e/a) ekler; dort-yonlu ekler ayri ele alinir.
_TWO_WAY_SUFFIXES = [("ler", "front"), ("lar", "back"), ("den", "front"),
                    ("dan", "back"), ("de", "front"), ("da", "back")]
_FOUR_WAY_SUFFIXES = ["dir", "dır", "dur", "dür"]


def _last_vowel(word: str) -> str | None:
    for char in reversed(word):
        if char in _FRONT or char in _BACK:
            return char
    return None


def tr_suffix_stats(text: str) -> dict:
    """Kural tabanli TR ek uyumu kontrolu (heuristik).

    Yalnizca iki-yonlu (e/a) ekleri (-ler/-lar, -de/-da, -den/-dan) ve dort
    yonlu -dir ekini kontrol eder; kokteki son unluye gore uyumu sinar.
    Alinti sozcukler ve ek olmayan rastlantisal son heceler yanlis pozitif
    uretebilir, bu yuzden oran bir *sinyal* olarak raporlanir, kesin hukum degil.
    """
    checked, violations, examples = 0, 0, []
    for word in _WORD_RE.findall(text.lower()):
        for suffix, expected in _TWO_WAY_SUFFIXES:
            if len(word) > len(suffix) + 1 and word.endswith(suffix):
                stem_vowel = _last_vowel(word[: -len(suffix)])
                if stem_vowel is None:
                    continue
                checked += 1
                actual = "front" if stem_vowel in _FRONT else "back"
                if actual != expected:
                    violations += 1
                    if len(examples) < 5:
                        examples.append(word)
                break
        else:
            for suffix in _FOUR_WAY_SUFFIXES:
                if len(word) > len(suffix) + 1 and word.endswith(suffix):
                    stem_vowel = _last_vowel(word[: -len(suffix)])
                    if stem_vowel is None:
                        continue
                    checked += 1
                    front = stem_vowel in _FRONT
                    rounded = stem_vowel in "oöuü"
                    expected = ("d" + ("ü" if rounded else "i") if front
                                else "d" + ("u" if rounded else "ı")) + "r"
                    if suffix != expected:
                        violations += 1
                        if len(examples) < 5:
                            examples.append(word)
                    break
    return {
        "checked": checked,
        "violations": violations,
        "rate": round(violations / checked, 4) if checked else None,
        "examples": examples,
    }


def tr_char_ratio(text: str) -> float | None:
    """Metindeki harflerin ne kadari Turkce'ye ozgu harflerden (çğıöşü...)."""
    letters = _WORD_RE.findall(text)
    if not letters:
        return None
    special = set("çğıöşüâîûÇĞİÖŞÜ")
    total = sum(len(word) for word in letters)
    hits = sum(1 for word in letters for char in word if char in special)
    return round(hits / total, 4)


def generation_metrics(token_ids: list[int], text: str) -> dict:
    """Tek bir uretim icin objektif metrikler (yargic LLM yok)."""
    return {
        "tokens": len(token_ids),
        "empty": not token_ids,
        "distinct1": round(distinct_n(token_ids, 1), 4),
        "distinct2": round(distinct_n(token_ids, 2), 4),
        "distinct3": round(distinct_n(token_ids, 3), 4),
        "repeat4": round(repeat_n(token_ids, 4), 4),
        "max_ngram4": max_ngram_count(token_ids, 4),
        "entropy_bits": round(token_entropy(token_ids), 4),
        "entropy_norm": round(normalized_entropy(token_ids), 4),
        "compression_ratio": round(compression_ratio(text), 4),
        "tr_suffix": tr_suffix_stats(text),
    }


def generation_prompt_score(metrics: dict) -> float:
    """Istem basina 0-100 uretim puani.

    Agirliklar: tekrarsizlik 0.4, distinct-2 0.3, entropi (normalize) 0.3.
    Bos uretim 0 puan alir. Bu puan akiciligi degil dejenerasyonu olcer;
    rastgele token dizisi de yuksek alabilir (README'de sinirlama notu).
    """
    if metrics.get("empty"):
        return 0.0
    non_repeat = 1.0 - float(metrics.get("repeat4", 0.0))
    return 100.0 * (0.4 * non_repeat + 0.3 * float(metrics.get("distinct2", 0.0))
                   + 0.3 * float(metrics.get("entropy_norm", 0.0)))


# --- throughput --------------------------------------------------------------


def throughput_summary(stats: list[dict]) -> dict:
    """Istek istatistiklerinden istemci tarafi throughput ozeti."""
    if not stats:
        return {"requests": 0}
    seconds = sum(float(s.get("seconds", 0.0)) for s in stats)
    prompt_tokens = sum(int(s.get("prompt_tokens", 0)) for s in stats)
    completion_tokens = sum(int(s.get("completion_tokens", 0)) for s in stats)
    latencies = sorted(float(s.get("seconds", 0.0)) for s in stats)

    def percentile(frac: float) -> float:
        index = min(len(latencies) - 1, max(0, int(round(frac * (len(latencies) - 1)))))
        return round(latencies[index], 4)

    return {
        "requests": len(stats),
        "retries": sum(int(s.get("retries", 0)) for s in stats),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "request_seconds": round(seconds, 3),
        "prompt_tokens_per_s": round(prompt_tokens / seconds, 2) if seconds > 0 else None,
        "completion_tokens_per_s": round(completion_tokens / seconds, 2) if seconds > 0 else None,
        "latency_p50_s": percentile(0.50),
        "latency_p95_s": percentile(0.95),
        "note": ("Istek basina duvar zamani; toplu isteklerde tek istekte birden cok "
                 "istem islenir. Sunucu sayaclari (vllm_metrics) ile birlikte okunmali."),
    }


# --- rapor semasi -------------------------------------------------------------

_REQUIRED_META = ["model", "base_url", "generated_at", "seed", "decoding", "judge"]


def validate_report(report: dict) -> list[str]:
    """JSON raporunun yapisal dogrulamasi; hata mesajlari listesi dondurur."""
    errors: list[str] = []
    version = report.get("schema_version")
    if not isinstance(version, str) or not version.startswith("bench_vllm_v2"):
        errors.append(f"schema_version gecersiz: {version!r}")
    meta = report.get("meta")
    if not isinstance(meta, dict):
        errors.append("meta yok ya da sozluk degil")
        meta = {}
    errors.extend(f"meta.{key} eksik" for key in _REQUIRED_META if key not in meta)
    categories = report.get("categories")
    if not isinstance(categories, dict) or not categories:
        errors.append("categories bos ya da sozluk degil")
        categories = {}
    for name, category in categories.items():
        if not isinstance(category, dict):
            errors.append(f"{name}: kategori sozluk degil")
            continue
        if category.get("name") != name:
            errors.append(f"{name}: name alani '{category.get('name')}'")
        score = category.get("score")
        if not isinstance(score, (int, float)) or not 0 <= score <= 100:
            errors.append(f"{name}: score 0-100 disinda: {score!r}")
        chance = category.get("chance")
        if chance is not None and (not isinstance(chance, (int, float)) or not 0 <= chance <= 100):
            errors.append(f"{name}: chance 0-100 disinda: {chance!r}")
        normalized = category.get("normalized")
        if normalized is not None and (not isinstance(normalized, (int, float))
                                       or not 0 <= normalized <= 1):
            errors.append(f"{name}: normalized 0-1 disinda: {normalized!r}")
        if not isinstance(category.get("metrics"), dict):
            errors.append(f"{name}: metrics sozluk degil")
        weight = category.get("weight")
        if not isinstance(weight, (int, float)) or weight <= 0:
            errors.append(f"{name}: weight pozitif degil: {weight!r}")
    total = report.get("total")
    if not isinstance(total, dict):
        errors.append("total yok")
    else:
        raw = total.get("raw")
        if not isinstance(raw, (int, float)) or not 0 <= raw <= 100:
            errors.append(f"total.raw 0-100 disinda: {raw!r}")
        normalized = total.get("normalized")
        if normalized is not None and (not isinstance(normalized, (int, float))
                                       or not 0 <= normalized <= 1):
            errors.append(f"total.normalized 0-1 disinda: {normalized!r}")
    if not isinstance(report.get("weights"), dict) or not report["weights"]:
        errors.append("weights bos ya da sozluk degil")
    if "repeat_stability" in report and report["repeat_stability"] is not None:
        stability = report["repeat_stability"]
        if not isinstance(stability, dict) or "per_category" not in stability:
            errors.append("repeat_stability.per_category eksik")
    return errors


def diff_stability(runs: list[dict], categories: list[str]) -> dict:
    """Ayni ayarlarla yapilan tekrar kosular arasindaki puan farki (gurultu tabani).

    ``runs`` her biri {kategori: puan} sozlugu olan kosu listesidir. Her kategori
    icin kosular arasi maksimum mutlak fark raporlanir; toplam gurultu tabani
    bunlarin en buyugudur.
    """
    per_category: dict[str, dict] = {}
    for name in categories:
        values = [float(run[name]) for run in runs if name in run]
        if len(values) < 2:
            per_category[name] = {"scores": values, "spread": None}
            continue
        per_category[name] = {
            "scores": values,
            "spread": round(max(values) - min(values), 4),
        }
    spreads = [v["spread"] for v in per_category.values() if v["spread"] is not None]
    return {
        "runs": len(runs),
        "per_category": per_category,
        "noise_floor": round(max(spreads), 4) if spreads else None,
        "note": ("Ayni seed ve greedy kodlama ile bile vLLM cekirdeklerinin atomik "
                 "toplama sirasi ~1e-3 nat/token oynayabilir; bu taban, regresyon "
                 "esiginden kucuk olmali."),
    }


# --- ortak kategori birlestiricileri -----------------------------------------


def finalize_category(name: str, score: float, weight: int, chance: float | None,
                      metrics: dict, items: list | None = None,
                      n: int | None = None) -> dict:
    category = {
        "name": name,
        "n": n if n is not None else len(items or []),
        "score": round(clamp(score, 0.0, 100.0), 2),
        "weight": weight,
        "chance": None if chance is None else round(chance, 2),
        "normalized": normalize_score(score, chance),
        "metrics": metrics,
    }
    if items is not None:
        category["items"] = items
    return category


def total_scores(categories: list[dict]) -> dict:
    """Ham ve sans-normalize agirlikli toplamlar."""
    if not categories:
        return {"raw": 0.0, "normalized": None, "normalized_weights": {}}
    weight_sum = sum(c["weight"] for c in categories)
    raw = sum(c["score"] * c["weight"] for c in categories) / weight_sum
    eligible = [c for c in categories if c.get("normalized") is not None]
    normalized = None
    if eligible:
        eligible_weight = sum(c["weight"] for c in eligible)
        normalized = sum(c["normalized"] * c["weight"] for c in eligible) / eligible_weight
    propagated = _propagated_total_ci(categories, weight_sum)
    return {
        "raw": round(raw, 2),
        "normalized": None if normalized is None else round(normalized, 4),
        "normalized_weights": {c["name"]: c["weight"] for c in eligible},
        "ci95": propagated,
        "note": ("ci95, kategori GA'larindan bagimsizlik varsayimiyla yayilir: "
                 "sqrt(sum((w_i * yari_genislik_i)^2)) / sum(w_i)."),
    }


def _propagated_total_ci(categories: list[dict], weight_sum: int) -> list[float] | None:
    halves = []
    for category in categories:
        interval = category.get("metrics", {}).get("ci95_score")
        if not interval or len(interval) != 2:
            continue
        halves.append(category["weight"] * (interval[1] - interval[0]) / 2)
    if not halves or weight_sum <= 0:
        return None
    half = math.sqrt(sum(h * h for h in halves)) / weight_sum
    raw = sum(c["score"] * c["weight"] for c in categories) / weight_sum
    return [round(max(0.0, raw - half), 2), round(min(100.0, raw + half), 2)]
