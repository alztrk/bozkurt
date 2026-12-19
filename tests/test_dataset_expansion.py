"""Dataset expansion: programatik ureticiler + pack dogrulamalari."""

import csv
import random
import struct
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
from dataset_expansion.pack import norm_hash  # noqa: E402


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


def test_logical_subset_plan_groups_equivalent_manifests(tmp_path):
    import json

    from dataset_expansion.logical_subset import plan, scan

    base = {"pool_tokens": 1000, "seed": 0, "vocab_fingerprint": 7,
            "unique_fraction_of_pool": 1.0, "unique_tokens": 1000, "holdout_tokens": 10}
    for name, epochs in (("a", 1), ("b", 2), ("c", 3)):
        d = tmp_path / name
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({**base, "recommended_epochs": epochs}))
    half = tmp_path / "half"
    half.mkdir()
    (half / "manifest.json").write_text(json.dumps({**base, "unique_fraction_of_pool": 0.5,
                                                     "unique_tokens": 500}))
    entries = scan(tmp_path)
    p = plan(entries, {"c"})
    assert {r["name"] for r in p["redundant"]} == {"a", "b"}
    assert all(r["canonical"] == "c" for r in p["redundant"])
    assert "half" not in {r["name"] for r in p["redundant"]}


def test_scraper_helpers(tmp_path):
    from dataset_expansion.scrape import Frontier, MainContent, quality_ok

    parser = MainContent()
    parser.feed(
        "<html><head><title>Baslik</title><script>var x=1;</script></head>"
        "<body><nav>menu menu</nav><h1>Konu</h1><p>Birinci paragraf metni.</p>"
        "<style>p{color:red}</style><p>Ikinci paragraf.</p><footer>alt bilgi</footer></body></html>")
    text = parser.text
    assert "Konu" in text and "Birinci paragraf" in text and "Ikinci paragraf" in text
    assert "menu" not in text and "var x" not in text and "alt bilgi" not in text
    assert parser.title == "Baslik"

    assert quality_ok("kelime " * 80)
    assert not quality_ok("kisa")
    assert not quality_ok("ayni satir\n" * 100)

    f = Frontier(tmp_path / "frontier.sqlite")
    assert f.add("https://a.example/x", 0)
    assert not f.add("https://a.example/x", 0)  # URL dedup
    assert f.take(1) == [("https://a.example/x", 0)]
    f.finish("https://a.example/x", "fetched", 200)
    assert f.counts() == {"fetched": 1}
    f.close()
    # resume: ayni sqlite yeniden acilinca durum korunur
    f2 = Frontier(tmp_path / "frontier.sqlite")
    assert f2.counts() == {"fetched": 1}
    assert not f2.add("https://a.example/x", 0)
    f2.close()


def test_verify_arith_catches_bad_chains_and_units():
    from dataset_expansion.verify_arith import verify_record

    assert verify_record("W = 40 × 3.3 = 132.0 J")[0] == "pass"
    # cok terimli zincir (eski surumun yanlis-pozitif verdigi durum)
    assert verify_record("Ep = 224 × 9,8 × 52 = 114150.4 J")[0] == "pass"
    assert verify_record("2 + 3 = 6")[0] == "fail"
    # joule -> kWh birim hatasi
    assert verify_record("E = 27924480 J = 27.9245 kWh")[0] == "fail"
    assert verify_record("E = 27924480 J = 7.7568 kWh")[0] == "pass"
    # hic zincir yoksa denetlenemez
    assert verify_record("Bu metinde hesap yok.")[0] == "unchecked"


def test_fetch_rendered_invokes_browser_and_handles_errors(monkeypatch):
    import subprocess as sp

    from dataset_expansion import scrape as sc

    calls = {}

    class Fake:
        def __init__(self, rc, stdout, stderr=b""):
            self.returncode, self.stdout, self.stderr = rc, stdout, stderr

    def fake_run(argv, capture_output, timeout):
        calls["argv"], calls["timeout"] = argv, timeout
        return Fake(0, b"<html>rendered</html>")

    monkeypatch.setattr(sc.subprocess, "run", fake_run)
    data, ctype, status = sc.fetch_rendered("obscura.exe", "https://a.example/x", 7)
    assert data == b"<html>rendered</html>" and ctype == "text/html" and status == 200
    assert calls["argv"] == ["obscura.exe", "fetch", "https://a.example/x", "--dump", "html", "--quiet"]
    assert calls["timeout"] == 37

    monkeypatch.setattr(sc.subprocess, "run", lambda *a, **k: Fake(1, b"", b"boom"))
    assert sc.fetch_rendered("obscura.exe", "https://a.example/y", 5) == (b"", "boom", 0)

    def timeout_run(*a, **k):
        raise sp.TimeoutExpired(cmd="obscura", timeout=1)

    monkeypatch.setattr(sc.subprocess, "run", timeout_run)
    assert sc.fetch_rendered("obscura.exe", "https://a.example/z", 5) == (b"", "timeout", 0)


def test_validate_collection_accepts_valid_and_rejects_corrupt(tmp_path):
    import subprocess

    vocab = ROOT / "data" / "tokenizer_16k_v2.vocab"
    if not vocab.exists():
        import pytest
        pytest.skip("vocab yok")
    from dataset_expansion.pack import generate_pack

    out = tmp_path / "coll"
    generate_pack(out, vocab, count_per_lang=20, seed=3, langs=("tr",))
    cmd = [sys.executable, str(ROOT / "scripts" / "dataset_expansion" / "validate_collection.py"),
           "--collection", str(out), "--vocab", str(vocab)]
    ok = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "DOĞRULAMA TAMAM" in ok.stdout

    shard = next(out.rglob("*.btok"))
    data = shard.read_bytes()
    shard.write_bytes(data[:-3])  # tek baytli/kesik -> reddedilmeli
    bad = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    assert bad.returncode == 1
    assert "HATA" in bad.stdout


def test_generate_one_respects_allowed_categories():
    import random as _random

    from dataset_expansion.generators import category_of, generate_one

    rng = _random.Random(0)
    for _ in range(200):
        ex = generate_one(rng, "tr", {"math", "science"})
        assert ex.category in {"math", "science"}
    cats = {category_of(g) for g in __import__("dataset_expansion.generators", fromlist=["GENERATORS"]).GENERATORS}
    assert {"math", "logic", "code", "science"} <= cats


def test_scan_existing_hashes_rust_path_matches_python(tmp_path):
    from dataset_expansion.pack import norm_hash, scan_existing_hashes

    d = tmp_path / "docs"
    d.mkdir()
    records = ["Merhaba  Dünya", "İkinci kayıt", "Üçüncü  kayıt\nsatır"]
    (d / "a.txt").write_text("\n\n".join(records) + "\n", encoding="utf-8")
    expected = {norm_hash(r) for r in records}
    got = scan_existing_hashes(d, cache_dir=tmp_path / "cache")
    assert got == expected
    # ikinci cagri onbellekten ayni sonucu vermeli
    assert scan_existing_hashes(d, cache_dir=tmp_path / "cache") == expected
    assert (tmp_path / "cache").exists()


def test_skeleton_ignores_numbers():
    assert skeleton("x = 42 ve 7") == skeleton("x = 5 ve 99")


def test_pack_roundtrip(tmp_path):
    vocab = ROOT / "data" / "tokenizer_16k_v2.vocab"
    if not vocab.exists():
        import pytest
        pytest.skip("vocab yok (worktree'de data untracked)")
    from dataset_expansion.pack import generate_pack

    summary = generate_pack(tmp_path / "out", vocab, count_per_lang=60, seed=5, langs=("tr",))
    assert summary["docs_new"]["tr"] == 60
    assert summary["tokens_new"]["tr"] > 1000

    from bozkurt.dataset.btid import HEADER_SIZE, load_shards

    shards = load_shards(tmp_path / "out" / "tokenized")
    total = sum(len(s) for s in shards)
    for s in shards:
        spans = s.document_spans()  # BOS/EOS dengesi
        assert len(spans) >= 1
        s.close()
    rows = list(csv.DictReader(open(tmp_path / "out" / "manifest.csv", encoding="utf-8")))
    assert len(rows) == 60
    assert sum(int(r["tokens"]) for r in rows) == \
        total + sum(int(r["tokens"]) for r in rows if r["split"] == "eval")
    hashes = [r["doc_hash"] for r in rows]
    assert len(set(hashes)) == len(hashes)  # exact dedup
    # BTID basligi ham baytlarla da dogrulanir
    p = next((tmp_path / "out" / "tokenized").rglob("*.btok"))
    magic, version, _res, vocab_size, _fp = struct.Struct("<4sHHIQ").unpack(p.read_bytes()[:HEADER_SIZE])
    assert magic == b"BTID" and version == 2 and vocab_size > 0

