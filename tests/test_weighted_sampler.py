"""Ağırlıklı dil dengeleme testleri."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bozkurt.dataset.weighted_sampler import (  # noqa: E402
    WeightedShardSampler,
    compute_language_weights,
)


def test_balances_tr_en_to_target():
    plan = compute_language_weights({"tr": 16_516, "en": 23_641},
                                    target={"tr": 0.5, "en": 0.5}, max_repeat=4.0)
    assert plan.ok(tolerance=0.001)
    assert plan.weights["tr"] > plan.weights["en"]  # TR daha çok tekrar edilir
    assert abs(sum(plan.expected_share.values()) - 1.0) < 1e-9


def test_cap_prevents_excessive_repetition():
    # TR çok küçük; 1.0 çarpan sınırıyla hedefe ulaşılamaz ama raporlanır
    plan = compute_language_weights({"tr": 1, "en": 99},
                                    target={"tr": 0.5, "en": 0.5}, max_repeat=1.0)
    assert plan.capped
    assert not plan.ok()
    assert plan.expected_share["tr"] < 0.5


def test_missing_language_raises():
    import pytest
    with pytest.raises(ValueError):
        compute_language_weights({"tr": 10}, target={"tr": 0.5, "en": 0.5})


def test_shard_sampler_is_deterministic_and_respects_weights():
    shards = ["a", "b", "c", "d"]
    lang_of = {"a": "tr", "b": "tr", "c": "en", "d": "en"}
    plan = compute_language_weights({"tr": 100, "en": 300},
                                    target={"tr": 0.5, "en": 0.5})
    s1 = WeightedShardSampler(shards, lang_of, plan, seed=7)
    s2 = WeightedShardSampler(shards, lang_of, plan, seed=7)
    draws1 = [s1.sample() for _ in range(200)]
    draws2 = [s2.sample() for _ in range(200)]
    assert draws1 == draws2  # deterministik
    share = {lang: draws1.count(shard) / len(draws1)
             for shard, lang in ((x, lang_of[x]) for x in set(draws1))}
    tr_share = sum(v for k, v in share.items() if k == "tr")
    assert 0.35 < tr_share < 0.65
