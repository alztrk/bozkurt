"""Dil/kategori karisim tanimlari ve agirlikli ornekleyici.

V7 manifestlerindeki dil/kategori kirilimini (``data/pools_v7/*.json``,
``data/v7_index/final_index_v7_main.json``) bir hedef karisima cevirir. Fiziksel
veri kopyalanmaz; yalnizca shard basina ornekleme agirliklari degisir.

Ilke ``weighted_sampler.py`` ile aynidir:
- Hedef pay / havuz payi orani goreli carpani verir.
- Bir dil (ya da kategori) havuzunun ``max_repeat`` katindan fazla
  orneklenmez; asiri tekrar overfitting demektir.
- Cap devreye girerse gerceklesen pay hedeften sapar; plan bunu raporlar.

Karakter seti ASCII'dir; BPB bayt uzunlugunu dogrudan etkiler.

Kullanim::

    from bozkurt.dataset.mixture import (
        MIXTURES, load_manifest, plan_mixture, profile_from_final_index,
    )

    profile = profile_from_final_index(load_manifest("data/v7_index/final_index_v7_main.json"))
    plan = plan_mixture(profile, MIXTURES["tr_en_60_40"])
    print(plan.expected_share)
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, TypeVar

# (dil, kategori) ikilisi; orn. ("tr", "math").
Bucket = tuple[str, str]


# --- Manifest okuma -------------------------------------------------------------

def load_manifest(path: str | Path) -> dict:
    """JSON manifest dosyasini okur."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def profile_from_final_index(manifest: dict) -> dict[Bucket, int]:
    """``final_index_v7_main.json`` -> {(dil, kategori): egitim tokeni}.

    Yalnizca ``main.by_lang_category_train`` kullanilir; holdout, duplicate ve
    benchmark kayitlari indekste zaten dislanmistir.
    """
    main = manifest.get("main") or {}
    by_key = main.get("by_lang_category_train")
    if not by_key:
        raise ValueError("manifestte main.by_lang_category_train yok")
    profile: dict[Bucket, int] = {}
    for key, tokens in by_key.items():
        lang, _, category = key.partition("/")
        if not lang or not category:
            raise ValueError(f"gecersiz dil/kategori anahtari: {key!r}")
        profile[(lang, category)] = int(tokens)
    return profile


def pool_language_tokens(pool: dict) -> dict[str, int]:
    """Havuz manifesti (``pools_v7/pretraining.json``) -> dil token toplamlari."""
    return {lang: int(n) for lang, n in (pool.get("by_lang") or {}).items()}


def pool_category_tokens(pool: dict) -> dict[str, int]:
    """Havuz manifesti -> kategori token toplamlari."""
    return {cat: int(n) for cat, n in (pool.get("by_category") or {}).items()}


def language_totals(profile: dict[Bucket, int]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for (lang, _category), tokens in profile.items():
        totals[lang] = totals.get(lang, 0) + tokens
    return totals


def category_totals(profile: dict[Bucket, int]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for (_lang, category), tokens in profile.items():
        totals[category] = totals.get(category, 0) + tokens
    return totals


def shares(counts: dict) -> dict:
    """Sayim sozlugunu paya cevirir (toplam 1)."""
    total = sum(v for v in counts.values() if v > 0)
    if total <= 0:
        raise ValueError("pay hesabi icin pozitif toplam gerekli")
    return {k: v / total for k, v in counts.items() if v > 0}


# --- Karisim tanimlari ----------------------------------------------------------

@dataclass(frozen=True)
class MixtureSpec:
    """Bir karisim tarifi.

    - ``language_target`` None ise dil paylari havuzun dogal payidir; verilirse
      her dilin toplam payi budur ve dil icinde kategori oranlari dogaldir.
    - ``category_multiplier`` her dilin ICINDE uygulanir ve o dil icinde yeniden
      normalize edilir (orn. matematik 3x); boylece dil hedefi korunur.
    """

    name: str
    description: str
    language_target: dict[str, float] | None = None
    category_multiplier: dict[str, float] = field(default_factory=dict)


MIXTURES: dict[str, MixtureSpec] = {
    "natural": MixtureSpec(
        name="natural",
        description="Havuzun dogal dil/kategori dagilimi (agirlik yok).",
    ),
    "tr_en_50_50": MixtureSpec(
        name="tr_en_50_50",
        description="Dil dengesi TR %50 / EN %50; kategori oranlari dogal.",
        language_target={"tr": 0.5, "en": 0.5},
    ),
    "tr_en_60_40": MixtureSpec(
        name="tr_en_60_40",
        description="Dil dengesi TR %60 / EN %40; kategori oranlari dogal.",
        language_target={"tr": 0.6, "en": 0.4},
    ),
    "balanced_math_code": MixtureSpec(
        name="balanced_math_code",
        description=(
            "Dengeli dil (TR/EN 50/50) + matematik ve kod 3x. Ayri bir "
            "'mantik' kategorisi yok; mantik yaklasimi math + code'dur."
        ),
        language_target={"tr": 0.5, "en": 0.5},
        category_multiplier={"math": 3.0, "code": 3.0},
    ),
}


# --- Plan -----------------------------------------------------------------------

@dataclass
class MixturePlan:
    """Hedef karisim ve gerceklesebilir beklenti.

    ``weights`` goreli carpanlardir (ornekleme havuzu altinda ortalama 1).
    ``expected_share`` cap uygulandiktan sonra ornekleme havuzunda beklenen
    paydir; ``target_share`` ise manifestten gelen hedeftir.
    """

    name: str
    natural_share: dict[Bucket, float]
    available_share: dict[Bucket, float]
    target_share: dict[Bucket, float]
    weights: dict[Bucket, float]
    expected_share: dict[Bucket, float]
    capped: dict[Bucket, bool]
    max_repeat: float

    def ok(self, tolerance: float = 0.02) -> bool:
        return all(
            abs(self.expected_share.get(b, 0.0) - self.target_share[b]) <= tolerance
            for b in self.target_share
        )

    def expected_language_share(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for (lang, _category), share in self.expected_share.items():
            out[lang] = out.get(lang, 0.0) + share
        return out


def _validate_language_target(
    target: dict[str, float], available: dict[str, int]
) -> None:
    if not target:
        raise ValueError("language_target bos")
    if abs(sum(target.values()) - 1.0) > 1e-6:
        raise ValueError(f"language_target toplami 1 olmali: {sum(target.values())}")
    missing = set(target) - set(available)
    if missing:
        raise ValueError(f"hedefte havuzda olmayan dil: {sorted(missing)}")
    if any(v < 0 for v in target.values()):
        raise ValueError("language_target negatif olamaz")


def plan_mixture(
    profile: dict[Bucket, int],
    spec: MixtureSpec,
    max_repeat: float = 4.0,
    available: dict[Bucket, int] | None = None,
) -> MixturePlan:
    """Manifest profilinden karisim plani cikarir.

    ``profile`` hedefi tanimlar (tam korpus). ``available`` verilirse agirliklar
    bu ornekleme havuzuna gore cozulur (orn. pilotun sectigi shard'lar); boylece
    hedef pay havuzda gercekten tutturulur. Verilmezse havuz profilin kendisidir.

    ``max_repeat`` bir birimin havuzunun kac katina kadar orneklenebilecegini
    sinirlar (``weighted_sampler.compute_language_weights`` ile ayni kural).
    """
    counts = {bucket: n for bucket, n in profile.items() if n > 0}
    if not counts:
        raise ValueError("profil bos")
    pool = {bucket: n for bucket, n in (available or profile).items() if n > 0}
    if not pool:
        raise ValueError("ornekleme havuzu bos")
    missing = set(pool) - set(counts)
    if missing:
        raise ValueError(f"havuzda hedef profilde olmayan kova: {sorted(missing)}")
    if max_repeat <= 0:
        raise ValueError("max_repeat pozitif olmali")
    natural = shares(counts)
    available_share = shares(pool)
    pool_total = float(sum(pool.values()))

    if spec.language_target is not None:
        _validate_language_target(spec.language_target, language_totals(counts))

    # 1) Dil icinde kategori carpanlari (her dil kendi icinde normalize).
    within: dict[Bucket, float] = {}
    for lang in language_totals(counts):
        lang_buckets = [b for b in counts if b[0] == lang]
        lang_total = sum(counts[b] for b in lang_buckets)
        weighted = {
            b: counts[b] / lang_total * spec.category_multiplier.get(b[1], 1.0)
            for b in lang_buckets
        }
        norm = sum(weighted.values())
        for b, value in weighted.items():
            within[b] = value / norm

    # 2) Dil hedefi (yoksa manifestin dogal dil payi).
    lang_share = (
        dict(spec.language_target)
        if spec.language_target is not None
        else shares(language_totals(counts))
    )
    target = {b: lang_share[b[0]] * share for b, share in within.items()}
    target_total = sum(target.values())
    target = {bucket: value / target_total for bucket, value in target.items()}

    # 3) Agirliklar ornekleme havuzuna gore; cap havuzun kendi payina uygulanir.
    raw = {bucket: target[bucket] / available_share[bucket] for bucket in pool}
    weights = {bucket: min(raw[bucket], max_repeat) for bucket in pool}
    mean = sum(weights[bucket] * pool[bucket] for bucket in pool) / pool_total
    weights = {bucket: value / mean for bucket, value in weights.items()}
    mass = sum(weights[bucket] * pool[bucket] for bucket in pool)
    expected = {bucket: weights[bucket] * pool[bucket] / mass for bucket in pool}
    capped = {bucket: weights[bucket] < raw[bucket] - 1e-9 for bucket in pool}
    return MixturePlan(
        name=spec.name,
        natural_share=natural,
        available_share=available_share,
        target_share=target,
        weights=weights,
        expected_share=expected,
        capped=capped,
        max_repeat=max_repeat,
    )


def weights_for_shards(
    plan: MixturePlan, bucket_of_shard: list[Bucket]
) -> list[float]:
    """Shard listesi icin ``TokenBatcher(shard_weights=...)`` carpanlari.

    Ayni kovadaki her shard ayni carpani alir; pencere sayisi tabani zaten
    shard uzunluguyla orantili oldugu icin kova payi hedefe yaklasir.
    """
    weights = []
    for bucket in bucket_of_shard:
        if bucket not in plan.weights:
            raise ValueError(f"planda olmayan kova: {bucket}")
        weights.append(plan.weights[bucket])
    return weights


# --- Agirlikli ornekleyici -------------------------------------------------------

T = TypeVar("T")


class WeightedBucketSampler(Generic[T]):
    """Kova (dil/kategori) payina gore oge secer; kova icinde tekduze.

    ``weighted_sampler.WeightedShardSampler`` ile ayni ilke: kova secimi
    planin beklenen payiyla, oge secimi deterministik RNG ile yapilir.
    """

    def __init__(
        self,
        items_by_bucket: dict[Bucket, list[T]],
        plan: MixturePlan,
        seed: int = 0,
    ) -> None:
        self.items_by_bucket = {
            bucket: list(items)
            for bucket, items in items_by_bucket.items()
            if items and bucket in plan.expected_share
        }
        if not self.items_by_bucket:
            raise ValueError("orneklenecek kova yok")
        mass = sum(plan.expected_share[b] for b in self.items_by_bucket)
        self.buckets = list(self.items_by_bucket)
        self.shares = {
            bucket: plan.expected_share[bucket] / mass for bucket in self.buckets
        }
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return sum(len(items) for items in self.items_by_bucket.values())

    def sample(self) -> T:
        draw = self.rng.random()
        acc = 0.0
        for bucket in self.buckets:
            acc += self.shares[bucket]
            if draw < acc:
                return self.rng.choice(self.items_by_bucket[bucket])
        return self.rng.choice(self.items_by_bucket[self.buckets[-1]])

    def expected_language_share(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for (lang, _category), share in self.shares.items():
            out[lang] = out.get(lang, 0.0) + share
        return out
