"""Programatik üreteçler: kapsam, holdout, alan doğruluğu, kota seçimi."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from dataset_expansion.generators import (  # noqa: E402
    GENERATORS,
    generate_one,
    holdout_key,
    is_holdout,
    skeleton,
)


def test_all_generators_produce_verified_examples():
    rng = random.Random(1234)
    for gen in GENERATORS:
        for lang in ("tr", "en"):
            ex = gen(rng, lang)  # uretec kendi ic dogrulamasini gecemezse hata firlatir
            assert ex.lang == lang
            assert ex.text.strip()
            assert ex.category in {"math", "logic", "science", "code", "concept", "instruction", "dialogue"}
            assert ex.staging_category in {"math", "code", "general"}
            assert 1 <= ex.difficulty <= 4
            if ex.fmt == "sft":
                assert "### Instruction:" in ex.text and "### Response:" in ex.text


def test_holdout_is_template_level_and_deterministic():
    seen_train_keys = set()
    rng = random.Random(99)
    n_eval = 0
    for _ in range(4000):
        ex = generate_one(rng, "tr")
        key = holdout_key(ex)
        if is_holdout(key):
            n_eval += 1
            assert key not in seen_train_keys
        else:
            seen_train_keys.add(key)
    assert n_eval > 50  # eval bos degil


def test_spatial_coordinates_match_moves():
    import re

    from dataset_expansion.generators import _logic_sets_spatial

    rng = random.Random(7)
    checked = 0
    for _ in range(300):
        ex = _logic_sets_spatial(rng, "en")
        if ex.subcategory != "spatial":
            continue
        moves = re.findall(r"(\d+) steps (east|west|north|south)", ex.text)
        if len(moves) != 4:
            continue
        dx = sum(int(n) * (1 if d == "east" else -1 if d == "west" else 0) for n, d in moves)
        dy = sum(int(n) * (1 if d == "north" else -1 if d == "south" else 0) for n, d in moves)
        m = re.search(r"\((-?\d+), (-?\d+)\)", ex.text)
        assert m and (int(m.group(1)), int(m.group(2))) == (dx, dy), ex.text
        checked += 1
    assert checked > 50


def test_generate_one_respects_allowed_categories():
    from dataset_expansion.generators import category_of

    rng = random.Random(0)
    for _ in range(200):
        ex = generate_one(rng, "tr", {"math", "science"})
        assert ex.category in {"math", "science"}
    cats = {category_of(g) for g in GENERATORS}
    assert {"math", "logic", "code", "science"} <= cats


def test_skeleton_ignores_numbers():
    assert skeleton("x = 42 ve 7") == skeleton("x = 5 ve 99")
