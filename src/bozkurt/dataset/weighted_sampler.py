"""Dil/katman bazlı ağırlıklı örnekleme yardımcıları.

Havuzdaki doğal token dağılımı hedef dağılımdan farklı olabilir (ör. TR 16,5B
/ EN 23,6B). Eğitimde istenen dengeyi fiziksel veri kopyalayarak değil,
shard başına örnekleme ağırlıklarıyla kurarız.

- `compute_language_weights`: hedef paya göre göreli çarpan ve gerçekleşen
  payı hesaplar; tek dilin havuzundan `max_repeat` katından fazla örnekleme
  yapmaz (aşırı tekrar = overfitting).
- `WeightedShardSampler`: shard listesini dil payına göre ağırlıklandırır.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class BalancePlan:
    weights: dict[str, float]
    expected_share: dict[str, float]
    target: dict[str, float]
    capped: bool

    def ok(self, tolerance: float = 0.02) -> bool:
        return all(abs(self.expected_share[k] - self.target[k]) <= tolerance
                   for k in self.target)


def compute_language_weights(counts: dict[str, int],
                             target: dict[str, float] | None = None,
                             max_repeat: float = 4.0) -> BalancePlan:
    """Dil token sayılarından örnekleme çarpanlarını çıkarır.

    `weights` göreli çarpandır (ortalama 1'e normalize). `max_repeat` bir
    dilin havuzunun kaç katına kadar örneklenebileceğini sınırlar.
    """
    langs = [lang for lang, n in counts.items() if n > 0]
    if not langs:
        raise ValueError("sayılacak dil yok")
    total = sum(counts[lang] for lang in langs)
    if target is None:
        target = {lang: 1.0 / len(langs) for lang in langs}
    missing = set(target) - set(langs)
    if missing:
        raise ValueError(f"hedefte havuzda olmayan dil: {sorted(missing)}")
    raw = {lang: target[lang] / (counts[lang] / total) for lang in langs}
    weights = {lang: min(raw[lang], max_repeat) for lang in langs}
    # ortalamayı 1'e normalize et (yalnız oranlar önemli)
    mean = sum(weights[lang] * counts[lang] for lang in langs) / total
    weights = {lang: w / mean for lang, w in weights.items()}
    expected = {lang: counts[lang] * weights[lang] / total for lang in langs}
    capped = any(weights[lang] < raw[lang] - 1e-9 for lang in langs)
    return BalancePlan(weights=weights, expected_share=expected, target=target, capped=capped)


class WeightedShardSampler:
    """Dil payına göre shard seçen ağırlıklı örnekleyici (deterministik)."""

    def __init__(self, shards: list[str], lang_of: dict[str, str],
                 plan: BalancePlan, seed: int = 0) -> None:
        self.shards = shards
        self.lang_of = lang_of
        self.plan = plan
        self.rng = random.Random(seed)
        # Hedeflenen dil payini gerceklestirmek icin shard agirligi
        # expected_share / (o dildeki shard sayisi). Yalniz plan.weights
        # kullanilsaydi cok shard'li dil, token kütlesinden bagimsiz olarak
        # fazla orneklenirdi (TR/EN orani hedeften sapardi).
        per_lang: dict[str, int] = {}
        for shard in shards:
            lang = lang_of.get(shard, "und")
            per_lang[lang] = per_lang.get(lang, 0) + 1
        self.weights = [
            plan.expected_share.get(
                lang_of.get(s, "und"),
                plan.weights.get(lang_of.get(s, "und"), 1.0),
            ) / per_lang[lang_of.get(s, "und")]
            for s in shards
        ]
        self.total = sum(self.weights)
        if self.total <= 0:
            raise ValueError("shard ağırlıkları sıfır")

    def __len__(self) -> int:
        return len(self.shards)

    def sample(self) -> str:
        draw = self.rng.random() * self.total
        acc = 0.0
        for shard, weight in zip(self.shards, self.weights):
            acc += weight
            if draw < acc:
                return shard
        return self.shards[-1]

    def expected_language_share(self) -> dict[str, float]:
        shares: dict[str, float] = {}
        for shard, weight in zip(self.shards, self.weights):
            lang = self.lang_of.get(shard, "und")
            shares[lang] = shares.get(lang, 0.0) + weight / self.total
        return shares
