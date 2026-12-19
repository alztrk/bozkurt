"""Pack hattı: BTID roundtrip, Rust hash köprüsü, koleksiyon doğrulayıcı."""

import csv
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))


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


def test_scan_existing_hashes_concurrent_workers_share_cache(tmp_path):
    """4 süreç aynı boş önbelleği aynı anda yazmaya çalışırken çökmemeli."""
    from concurrent.futures import ThreadPoolExecutor

    d = tmp_path / "docs"
    d.mkdir()
    for i in range(3):
        (d / f"s{i}.txt").write_text(
            "\n\n".join(f"Kayit {i}-{j}  metni." for j in range(50)) + "\n", encoding="utf-8")
    cache = tmp_path / "cache"
    code = (
        "import sys; sys.path.insert(0, r'%s'); "
        "from pathlib import Path; from dataset_expansion.pack import scan_existing_hashes; "
        "print(len(scan_existing_hashes(Path(r'%s'), cache_dir=Path(r'%s'))))"
        % (str(ROOT / "scripts"), str(d), str(cache))
    )

    def worker(_):
        return subprocess.run([sys.executable, "-c", code], capture_output=True,
                              text=True, encoding="utf-8")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(4)))
    for r in results:
        assert r.returncode == 0, r.stderr[-800:]
    counts = {r.stdout.strip() for r in results}
    assert len(counts) == 1 and counts.pop().isdigit()
    assert cache.exists()


def test_validate_collection_accepts_valid_and_rejects_corrupt(tmp_path):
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

