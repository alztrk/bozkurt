"""Yardımcı araçlar: mantıksal subset, scraper, aritmetik doğrulayıcı."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))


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
