"""V7 veri altyapisi entegrasyon dogrulamasi.

Kontrol eder:
- nihai sozluk: toplam boyut ve fingerprint
- tokenized_v7: tum shard basliklari (vocab boyutu + fingerprint)
- subsets_v7/holdout: manifest ve shard basliklari
- v7_index final indeks: corpus yolu, fingerprint, bolumleme kaniti
- staging keep-list: manifest vocab bilgisi ve toplamlar

Kullanim: python scripts/dataset_expansion/verify_v7.py
Hata varsa SystemExit ile durur (fail-fast).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from bozkurt.dataset.btid import fingerprint_of_vocab, read_header  # noqa: E402
from bozkurt.dataset.vocab import Vocab  # noqa: E402

VOCAB = ROOT / "data" / "v6_tokenizer" / "final_bpe_16k.vocab"


def check_headers(root: Path, vocab_size: int, fingerprint: int) -> int:
    seen = set()
    count = 0
    for path in root.rglob("*.btok"):
        vs, fp = read_header(path)
        seen.add((vs, fp))
        count += 1
    if seen != {(vocab_size, fingerprint)}:
        raise SystemExit(f"{root}: beklenmeyen basliklar {sorted(seen)[:5]}")
    return count


def main() -> int:
    vocab = Vocab.load(VOCAB)
    fp = fingerprint_of_vocab(VOCAB)
    vs = vocab.total_size
    print(f"sozluk           : {vs} toplam, {len(vocab.entries)} ogrenilmis, fingerprint {fp}")

    n = check_headers(ROOT / "data" / "tokenized_v7", vs, fp)
    print(f"tokenized_v7     : {n} shard basligi tutarli")

    n = check_headers(ROOT / "data" / "subsets_v7" / "holdout", vs, fp)
    holdout = json.loads((ROOT / "data" / "subsets_v7" / "holdout_manifest.json").read_text(encoding="utf-8"))
    if (holdout["vocab_size"], holdout["vocab_fingerprint"]) != (vs, fp):
        raise SystemExit("holdout manifesti sozlukle uyusmuyor")
    print(f"holdout          : {n} shard, {holdout['documents']:,} dokuman, {holdout['tokens']:,} token")

    final = json.loads((ROOT / "data" / "v7_index" / "final_index_v7_main.json").read_text(encoding="utf-8"))
    if Path(final["corpus"]).name != "tokenized_v7":
        raise SystemExit(f"final indeks corpus yolu: {final['corpus']}")
    if int(final["vocab_fingerprint"]) != fp:
        raise SystemExit("final indeks fingerprint uyusmuyor")
    if not final["partition_proof"]["ok"]:
        raise SystemExit("final indeks bolumleme kaniti basarisiz")
    print(f"final indeks     : train {final['metrics']['train_final']['tokens']:,} token, bolumleme OK")

    keep_path = ROOT / "data" / "v7_index" / "staging_keep_v7_bench" / "staging_keep_manifest.json"
    if not keep_path.exists():
        keep_path = ROOT / "data" / "v7_index" / "staging_keep_v7" / "staging_keep_manifest.json"
    if keep_path.exists():
        keep = json.loads(keep_path.read_text(encoding="utf-8"))
        if (keep.get("vocab_size"), keep.get("vocab_fingerprint")) not in ((None, None), (vs, fp)):
            raise SystemExit(f"staging keep manifesti sozlukle uyusmuyor: "
                             f"{keep.get('vocab_size')}, {keep.get('vocab_fingerprint')}")
        print(f"staging keep     : {keep['totals']['kept']:,} kayit, "
              f"{keep['totals']['kept_tokens']:,} token (V7 kosusu)")
    else:
        print("staging keep     : henuz yok (atlandi)")
    print("ENTEGRASYON DOGRULAMASI: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
